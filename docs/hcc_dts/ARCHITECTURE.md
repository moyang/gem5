# Heterogeneous Cache Coherence (HCC) and Direct Task Stealing (DTS) in gem5 v26

This document describes the microarchitectural, coherence-protocol, ISA, interconnect, and runtime infrastructure implemented on top of upstream **gem5 v26.0.0.0** to reproduce and re-evaluate:

> Moyang Wang, Tuan Ta, Lin Cheng, and Christopher Batten,  
> *"Efficiently Supporting Dynamic Task Parallelism on Heterogeneous Cache-Coherent Systems,"*  
> Proceedings of the 47th Annual International Symposium on Computer Architecture (**ISCA 2020**), DOI: `10.1109/ISCA45697.2020.00025`.

In addition to reproducing every baseline and proposed configuration from the ISCA 2020 paper (`MESI`, `DeNovoSync`, `GPU-WT`, `GPU-WB`, and `DTS` with User-Level Interrupts on `big.TINY`), this infrastructure compiles **both** `HCC_Two_Level` and gem5's production **Arm AMBA 5 CHI** coherence protocol into a single multi-protocol binary (`build_opts/RISCV_HCC`) so all coherence models run on the exact same RV64GC cores, Garnet 3.0 2D mesh, banked L2/HN-F, and DRAM channels.

---

## 1. System Architecture Overview (`configs/hcc_dts/big_tiny_mesh.py`)

The simulation runner builds the heterogeneous `big.TINY` tiled manycore from Table II and Figure 1 of the paper:

| Component | Paper Specification (Table II) | gem5 v26 Implementation |
|---|---|---|
| **ISA** | RV64GC | `RiscvISA` (RV64GC + custom ULI & whole-L1D cache ops) |
| **Big Core** | 4-way O3, 16-entry LQ/SQ, 128 PhysRegs, 128 ROB, 64KB 2-way L1I & L1D (1-cycle) | `RiscvO3CPU` (`fetchWidth=decodeWidth=renameWidth=issueWidth=commitWidth=4`, `LQEntries=16`, `SQEntries=16`, `numPhysIntRegs=numPhysFloatRegs=128`, `numROBEntries=128`) |
| **Tiny Core** | Single-issue in-order, 1-cycle non-memory execute, 4KB 2-way L1I & L1D (1-cycle) | `RiscvTimingSimpleCPU` + exact 6-bucket `execBreakdown` cycle accounting |
| **Shared L2** | Banked, 8-way, 512KB/bank (8 banks on 8×8; 32 banks on 8×32), 4-cycle data / 2-cycle tag | `HCC_Two_Level` `L2Cache_Controller` or `CHI_HNF` (`512kB`, 8-way, bottom row) |
| **On-Chip Network** | 8×8 (64-core) or 8×32 (256-core) 2D mesh, XY routing, 16B/flit, 1-cycle link & router | `GarnetNetwork` (Garnet 3.0), `ni_flit_size=16`, `vcs_per_vnet=4`, link weights `EW=1, NS=2` |
| **Main Memory** | 8 channels (16 GB/s) on 8×8; 32 channels (64 GB/s) on 8×32 | `SimpleMemory` (`2GB/s`, `40ns` per bottom-row bank, interleaved by cache-line bank bits) |
| **Placement** | 4 Big Cores evenly spaced on bottom row adjacent to L2/DRAM; Core 0 is Big Core 0 | `compute_placement()` assigns Big Cores to `bottom_row * num_cols + i * (num_cols // 4)` |

### Supported System Configurations (`--config`)

- **Homogeneous baselines**: `serial_io` (1 Tiny), `o3x1`, `o3x4`, `o3x8` (Big cores, MESI), `o3x8_chi` (8 Big cores, Arm AMBA 5 CHI).
- **Homogeneous-coherence `big.TINY` (4 Big + 60 Tiny on 8×8; 4 Big + 252 Tiny on 8×32)**:
  - `bt_mesi`: Full hardware MESI on all Big and Tiny cores.
  - `bt_chi`: Full Arm AMBA 5 CHI (`CHI_RNF` per core, `CHI_HNF` banked L2 + snoop filter, `CHI_SNF_MainMem` banked DRAM) on the identical Garnet 3.0 mesh.
- **Heterogeneous Cache Coherence (`big.TINY`, Big=MESI, Tiny=SW-Coherent)**:
  - `bt_hcc_dnv`: Tiny cores use **DeNovoSync** (`hcc_coherence_mode = 1`).
  - `bt_hcc_gwt`: Tiny cores use **GPU-WT** (`hcc_coherence_mode = 2`).
  - `bt_hcc_gwb`: Tiny cores use **GPU-WB** (`hcc_coherence_mode = 3`).
- **Direct Task Stealing (`big.TINY`, HCC + ULI hardware mesh)**:
  - `bt_hcc_dts_dnv`, `bt_hcc_dts_gwt`, `bt_hcc_dts_gwb`.

---

## 2. Heterogeneous Cache Coherence Protocol (`HCC_Two_Level`)

Files:
- `src/mem/ruby/protocol/HCC_Two_Level.slicc`
- `src/mem/ruby/protocol/HCC_Two_Level-msg.sm`
- `src/mem/ruby/protocol/HCC_Two_Level-L1cache.sm`
- `src/mem/ruby/protocol/HCC_Two_Level-L2cache.sm`
- `src/mem/ruby/protocol/Kconfig`
- `src/mem/ruby/protocol/RubySlicc_Exports.sm`, `RubySlicc_Types.sm`
- `src/mem/ruby/system/Sequencer.{py,hh,cc}`, `RubyPort.cc`
- `src/mem/ruby/structures/CacheMemory.{hh,cc}`, `src/mem/request.hh`

### 2.1 Spandex-Style Unified Shared L2

The shared banked L2 (`HCC_Two_Level-L2cache.sm`) acts as a Spandex-inspired coherence hub that seamlessly integrates MESI Big cores with software-coherent Tiny cores without requiring any directory sharer bitmask tracking for Tiny clean lines:

- **L2 Stable & Transient States**:
  - `NP` (not present), `SS` (shared by tracked MESI sharers), `M` (clean/dirty in L2, no exclusive owner), `MT` (exclusively owned by a MESI L1), `MT_DNV` (exclusively owned by a DeNovoSync L1).
  - Transient states `I_HCC` (miss for SW-coherent op), `SS_HCC` (invalidating MESI sharers before applying an HCC write/AMO/SC at L2), `MT_HCC` (recalling a line from a MESI or DeNovo owner before applying an HCC op at L2).
- **Zero Sharer Tracking for Clean Tiny Lines**:
  - `DNV_GETS` and `HCC_READ` never add the requesting Tiny L1 to `L2.Sharers` and never generate back-invalidations. Instead, Tiny L1s hold clean lines in state `C` (`AccessPermission:Maybe_Stale`) and invalidate all clean lines in a single cycle on `hcc.inval.all`.
- **Cross-Protocol Coherence Invariants**:
  - If a Tiny core issues `HCC_READ`, `HCC_WT`, `HCC_WB`, `HCC_AMO`, or `HCC_LL` to a line currently owned by a Big core (`MT`) or a DeNovo core (`MT_DNV`), L2 transitions to `MT_HCC`, recalls the dirty data from the owner (`INV`), merges/applies the HCC operation atomically in L2, and responds to the Tiny core.
  - If a Big core (`MESI`) or DeNovo core requests a line in `M` after GPU-WT/GPU-WB updates, L2 serves the merged line directly; modifying HCC ops on `SS` invalidate MESI sharers via `SS_HCC` first.

### 2.2 Per-Core L1 Coherence Modes (`Sequencer.hcc_coherence_mode`)

Each `L1Cache_Controller` and `Sequencer` is parameterized by `coherence_mode` (`0`–`3`):

| Mode | Protocol | Clean Read State | Write Policy | Atomics (AMO) & LL/SC | Whole-L1D Cache Ops |
|---|---|---|---|---|---|
| `0` | **MESI** (Big & `bt_mesi`) | `S` / `E` | Write-back, write-allocate, hardware-coherent (`M`) | Local in L1 (`E`/`M` + `LLSC_E`/`LLSC_M`) | `hcc.inval.all` & `hcc.flush.all` are 1-cycle no-ops |
| `1` | **DeNovoSync** | `C` (untracked) | Ownership-based (`DNV_GETX` → `DNV_M`) | Local in L1 after `DNV_GETX` (`DNV_M`, `DNV_LLSC_M`) | `hcc.inval.all` flashes `C → I` in 1 cycle; `hcc.flush.all` is no-op |
| `2` | **GPU-WT** | `C` (untracked) | Word-granular write-through, no-write-allocate (`HCC_WT` with `WriteMask`) | Remote at L2 (`HCC_AMO`, `HCC_LL`/`HCC_SC` + `LLHolders`) | `hcc.inval.all` flashes `C → I` in 1 cycle; `hcc.flush.all` is no-op |
| `3` | **GPU-WB** | `C` (untracked) | Word-granular write-back (`G_M` + per-line `WriteMask`), `noCoales=true` on store miss so distinct sub-line stores accumulate byte masks | Remote at L2 (`HCC_AMO`, `HCC_LL`/`HCC_SC` + `LLHolders`); if hit in local `G_M`, flushes dirty line to L2 first | `hcc.inval.all` flashes `C → I` in 1 cycle; `hcc.flush.all` drains all `G_M` lines to L2 via `HCC_WB` |

### 2.3 Word-Granular `WriteMask` & Remote L2 Atomics / LL-SC

- **False-Sharing Safety**: Under GPU-WT and GPU-WB, sibling tasks on different Tiny cores may write to distinct words of the same 64B cache line concurrently. `Sequencer::issueRequest()` populates the `RubyRequest` `WriteMask` with exact byte offsets and data (`WTData`), and `L1Cache_Entry.writeMask` ORs dirty byte masks across stores in `G_M`. On write-through (`HCC_WT`) or write-back (`HCC_WB`), L2 merges only masked bytes via `cache_entry.DataBlk.copyPartial(in_msg.DataBlk, in_msg.writeMask)`.
- **Remote L2 AMOs**: For `coherence_mode` `2` and `3`, `Sequencer::makeRequest()` routes `pkt->isAtomicOp()` as `RubyRequestType_ATOMIC_RETURN`, carrying the `AtomicOpFunctor` in `WriteMask`. L2 executes `cache_entry.DataBlk.atomicPartial(...)` and returns the pre-op value via `HCC_AMO_ACK`.
- **Remote L2 LL/SC**: Because GPU-WT and GPU-WB caches do not receive writer invalidations, local LL/SC monitors cannot detect remote writes. Instead, L1 forwards `Load_Linked` (`HCC_LL`) and `Store_Conditional` (`HCC_SC`) to L2. Each `L2Cache_Entry` maintains a `NetDest LLHolders` bitmask that records active LL reservations and is cleared on any write (`L1_GETX`, `L1_UPGRADE`, `DNV_GETX`, `HCC_WT`, `HCC_WB`, `HCC_AMO`, `HCC_SC_Hit`). `Sequencer::writeCallbackScRemote()` sets `pkt->req->setExtraData(scSuccess ? 1 : 0)` directly from L2's `HCC_SC_SUCCESS` / `HCC_SC_FAIL` response.

### 2.4 Whole-L1D Cache Management Instructions

Added under RISC-V `MISC-MEM` (`CBMOp` in `src/arch/riscv/isa/decoder.isa`):
- **`hcc.inval.all`** (`FUNCT12 = 0x010`, encoding `0x0101200f` with `rs1 = sp`): sets `Request::WHOLE_CACHE | Request::INVALIDATE`. `Sequencer` drains in-flight requests, enqueues `RubyRequestType_HCC_INV_ALL`, and `CacheMemory::invalidateCleanEntries()` flashes all `AccessPermission_Maybe_Stale` (`C`) lines to `I` in a single cycle while leaving `DNV_M` / `G_M` (`AccessPermission_Read_Write`) intact.
- **`hcc.flush.all`** (`FUNCT12 = 0x011`, encoding `0x0111200f` with `rs1 = sp`): sets `Request::WHOLE_CACHE | Request::CLEAN | Request::INVALIDATE`. On `GPU-WB` (`mode 3`), `Sequencer::hccFlushL1()` scans the L1D and issues `RubyRequestType_FLUSH` (`HCC_WB`) for every `AccessPermission_Read_Write` (`G_M`) line, stalling the core until all `WB_ACK`s return and recording `hcc.flushOps`, `hcc.flushLines`, and `hcc.flushCycles`.

---

## 3. RISC-V User-Level Interrupts (ULI) and `UliNetwork` Hardware Unit

Files:
- `src/dev/riscv/UliNetwork.py`, `uli_network.hh`, `uli_network.cc`, `SConscript`
- `src/arch/riscv/fault_codes.hh`, `regs/misc.hh`, `isa.cc`, `interrupts.cc`, `faults.cc`, `isa/decoder.isa`, `isa/includes.isa`
- `src/cpu/base.hh`, `src/cpu/o3/commit.cc`, `src/cpu/o3/fetch.cc`

### 3.1 RISC-V N-Extension U-Mode Interrupts in SE Mode

gem5 v26 removed legacy N-extension CSRs and guarded O3 interrupt fetch/commit with `FullSystem`. To model User-Level Interrupts cleanly in SE mode:
1. Re-added U-mode interrupt CSRs in `regs/misc.hh` and `isa.cc`: `ustatus` (`0x000`), `uie` (`0x004`), `utvec` (`0x005`), `uscratch` (`0x040`), `uepc` (`0x041`), `ucause` (`0x042`), `utval` (`0x043`), `uip` (`0x044`), with `USI_MASK` enabled in `MI_MASK` and `CSRMasks[RV64]`.
2. Re-added `INT_SOFTWARE_USER = 0` in `fault_codes.hh` and `interrupts.cc` (`globalMask()` enables `INT_SOFTWARE_USER` when `prv == PRV_U && status.uie`).
3. Implemented `uret` (`0x00200073`) in `decoder.isa`, restoring `ustatus.uie = ustatus.upie`, `ustatus.upie = 1`, jumping to `uepc`, and notifying `UliNetwork::notifyHandlerExit()`.
4. Handled `INT_SOFTWARE_USER` in `RiscvFault::invoke()` (`faults.cc`) in SE mode: notifies `UliNetwork::notifyInterruptTaken()` first, saves `upie = uie`, clears `uie = 0`, writes `uepc`/`ucause`/`utval`, and redirects PC to `utvec`.
5. Enabled SE-mode interrupt checking in `BaseCPU::checkInterrupts()`, `o3::Commit::commit()`, and `o3::Fetch::tick()`.

### 3.2 Custom ULI Hardware Unit CSRs & Cycle-Accurate Mesh (`UliNetwork`)

Five U-mode CSRs interface each core directly to its per-core ULI hardware unit:
- `0x800` (`uli_send_req`, W): Injects a single-word steal request (`dst_core = val[15:0]`, `payload = val[63:16]`) onto VC0.
- `0x801` (`uli_recv_resp`, R): Polls and pops the 1-entry response buffer (`bit 0 = valid`, `bit 1 = NACK`, `bits 23:8 = src_core`, `bits 63:24 = payload`).
- `0x802` (`uli_recv_req`, R): Reads and pops the 1-entry request buffer (`bit 0 = valid`, `bits 23:8 = src_core`, `bits 63:24 = payload`) and clears `INT_SOFTWARE_USER`.
- `0x803` (`uli_send_resp`, W): Injects a single-word ACK response (`dst_core = val[15:0]`, `payload = val[63:16]`) onto VC1.
- `0x804` (`uli_core_id`, R): Returns the core's hardware tile ID (`tc->cpuId()`).

`UliNetwork` models an `R × C` XY-routed 2D mesh using the physical `router_ids` placement from Figure 1, 2 virtual channels (`VC0 = req`, `VC1 = resp`) for deadlock freedom, 1-cycle channel latency, 1-cycle router latency, and per-link-per-VC contention queues (`linkFreeCycle`). If a request arrives when the target's `ustatus.uie == 0`, `inHandler == true`, or `reqBufValid == true`, the target's ULI hardware unit immediately replies with a single-word hardware NACK over VC1 without interrupting the core. Furthermore, if software clears `ustatus.uie` (`csrci ustatus, 1`) while an unaccepted request sits in `reqBufValid`, `UliNetwork::notifyUieDisabled()` flushes the buffer and returns a NACK, guaranteeing deadlock-free request/response pairing.

---

## 4. Tiny Core Cycle Breakdown & Upstream gem5 v26 Fixes

### 4.1 Six-Bucket Tiny Core Breakdown (`src/cpu/simple/timing.{hh,cc}`)

To reproduce Figure 7 faithfully without approximations, `TimingSimpleCPU` tracks the exact cycle cause of every cycle (`execBreakdown`):
1. `instFetchCycles` — waiting on I-cache fetch (`IcacheWaitResponse` / `IcacheWaitRetry`)
2. `dataLoadCycles` — waiting on D-cache regular load
3. `dataStoreCycles` — waiting on D-cache regular store
4. `atomicCycles` — waiting on AMO or LL/SC
5. `flushCycles` — waiting on `hcc.flush.all` / `hcc.inval.all`
6. `otherCycles` — compute and non-stalled cycles

By construction, the six buckets sum to `baseStats.numCycles` with zero error.

### 4.2 Upstream gem5 v26 Fixes Included in This Branch

During bring-up on macOS ARM64 and 64/256-core RV64GC SE mode, we fixed four genuine upstream gem5 v26 issues:
1. **`src/sim/process.cc` (`CLONE_*` on macOS)**: Upstream fell back to `#define CLONE_VM 0` when `<sched.h>` omitted Linux constants, silently turning every `pthread_create()` on macOS into a private-memory fork. Fixed to use standard Linux bitmasks (`0x100`, `0x400`, `0x10000`, `0x4000`).
2. **`src/sim/process.cc` & `src/arch/riscv/process.cc` (`useForClone` guard)**: Upstream `Process::initState()` and `RiscvProcess64::initState()` omitted `if (!useForClone)`, re-writing the entire multi-megabyte ELF/BSS image through `RubySystem::functionalWrite()` on every `pthread_create()` (63× on 64 cores, 255× on 256 cores) before immediately discarding the child page table. Guarding with `if (!useForClone)` sped up 64-core wall-clock simulation time by ~10× and eliminated 530 MB–2.1 GB of leaked guest RAM.
3. **`src/mem/ruby/network/garnet/GarnetNetwork.hh` & `flit.cc`**: Implemented 1-arg `GarnetNetwork::functionalRead(Packet *pkt)` dispatching non-partial-read protocol messages to `msg->functionalRead(pkt)` when `mask.getBlockSize() == 0`.
4. **CHI apples-to-apples NoC sizing (`configs/hcc_dts/big_tiny_mesh.py`)**: Configured `CHI` `data_channel_size = 64` (1 CHI `DAT` message per cache line) with Garnet 3.0 `ni_flit_size = 16` (5 flits per 72B data packet), matching `HCC_Two_Level` flit serialization on the identical 16B mesh.

---

## 5. Work-Stealing Runtimes and Benchmark Suite (`tests/hcc_dts/`)

- **Work-Stealing Runtime (`tests/hcc_dts/runtime/ws_runtime.hpp`)**:
  - `WS_MODE=0` (`*_mesi`): Figure 3(a) hardware-coherent work-stealing runtime (TTAS per-deque locks, coherent shared flags, zero cache-management ops) used for `o3x4`, `o3x8`, `o3x8_chi`, `bt_mesi`, and `bt_chi`.
  - `WS_MODE=1` (`*_hcc`): Figure 3(b) software-coherent HCC work-stealing runtime (`hcc.inval.all` on lock acquire / steal / join; `hcc.flush.all` on lock release / task completion / join).
  - `WS_MODE=2` (`*_dts`): Figure 3(c) Direct Task Stealing runtime with naked RV64GC ULI trap trampoline (`hcc_uli_trap_entry`), lock-free local `spawn()`/`deq()` guarded only by `uli_disable()`/`uli_enable()`, lazy `has_stolen_child` tracking so un-stolen subtrees avoid AMOs and cache ops completely, and automatic ULI disable (`csrci ustatus, 16`) when a steal empties a deque so idle cores reply via zero-trap hardware NACKs.
  - `WS_MODE=3` (`*_serial`): Zero-overhead single-thread serial baseline for `serial_io` and `o3x1`.
  - ROI delineation via RISC-V `m5_reset_stats` (`0x40` pseudo-op) and `m5_dump_stats` (`0x41` pseudo-op) excluding thread pool creation and graph/matrix initialization.
- **Benchmarks**:
  - All 5 Cilk-5 benchmarks (`tests/hcc_dts/benchmarks/cilk5_benchmarks.cpp`): `cs` (cilksort), `lu` (blocked LU), `mm` (recursive matrix multiply), `mt` (recursive matrix transpose), `nq` (N-Queens).
  - All 8 Ligra graph benchmarks (`tests/hcc_dts/benchmarks/ligra_benchmarks.cpp`) on a deterministic RMAT CSR generator: `bc` (Betweenness Centrality), `bf` (Bellman-Ford), `bfs` (BFS), `bfsbv` (BFS-BitVector), `cc` (Connected Components), `mis` (deterministic Maximal Independent Set), `radii` (Graph Radii), `tc` (Triangle Counting).

---

## 4. 2027 Architectural Extensions (`hcc-vdts-isca2027` Branch)

To evaluate Heterogeneous Cache Coherence and Virtualized Direct Task Stealing (`vDTS`) against modern 2027 baselines and multi-chiplet packages, this branch adds five hardware extensions on top of the base `HCC_Two_Level` + `CHI` infrastructure:

1. **Ratified RISC-V `Zacas` Remote Atomic CAS (`src/arch/riscv/isa/decoder.isa`)**:
   - Implements `amocas.w` and `amocas.d` (`opcode=0x2f`, `funct5=0x05`) via `AtomicGeneric3Op<uint32_t/uint64_t>` with consistent `Rd_sd` register handling.
   - Executes directly at the Arm AMBA 5 CHI Home Node (`AtomicLoad` at `CHI_HNF`) and the `HCC_Two_Level` shared L2 (`HCC_AMO`), enabling lock-free Chase-Lev + `Zacas` baselines.
2. **Pipelined `RiscvMinorCPU` Tiny Cores & Synchronous CMO Store-Buffer Drain (`src/cpu/minor/execute.cc`, `src/arch/riscv/isa/decoder.isa`, `src/cpu/o3/inst_queue.cc`)**:
   - Enables SE-mode `INT_SOFTWARE_USER` ULI delivery inside `MinorCPU` (`src/cpu/minor/execute.cc`).
   - Adds `RELEASE, STRICT_ORDER` flags to `hcc_inval_all` and `hcc_flush_all` (`decoder.isa`) so `MinorCPU`'s 4-entry store buffer drains completely to Ruby before executing whole-L1D cache maintenance operations and awaits L2 `WB_Ack` completion before retiring subsequent CSR writes.
   - Fixes an O3 `InstructionQueue::doSquash` bug (`!squashed_inst->isNonSpeculative()` in `src/cpu/o3/inst_queue.cc`) when speculatively squashing non-speculative full-barrier CMOs.
   - Exposed via `--tiny-cpu {minor,timing}` in `configs/hcc_dts/big_tiny_mesh.py`.
3. **Virtualized Direct Task Stealing (`vDTS` / `vUITT$` / `UPID`) (`src/dev/riscv/{UliNetwork.py,uli_network.{hh,cc}}`)**:
   - Models configurable `vUITT$` / posted-interrupt delivery latency (`--vuli-lookup-latency`, 0–300 cycles), shared-NoC VC contention (`--shared-noc-extra-cycles`), and periodic OS preemption `UPID.SN=1` steal-NACK windows (`--preempt-interval`, `--preempt-duration`).
   - Tracks `vUittHits`, `vUittPreemptNacks`, `vUittAsidNacks`, and `ucieCrossings` in `stats.txt`.
4. **Symmetric Multi-Chiplet UCIe 2.0 Packages (`configs/hcc_dts/big_tiny_mesh.py`)**:
   - Supports arbitrary $R_c \times C_c$ chiplet grids via `--chiplet-rows`, `--chiplet-cols`, and `--ucie-latency` (default 20 cycles = 10 ns at 2 GHz for UCIe 2.0 die-to-die bridges).
   - Places 1 Big O3 core, $N/C - 1$ Tiny cores, $L2/C$ L2/HN-F banks, and $M/C$ DRAM/SN-F channels symmetrically on each chiplet with contiguous per-chiplet worker IDs, automatically adding `--ucie-latency` to all inter-chiplet Garnet 3.0 and `vULI` bridge links.

---

## 5. `Sluice` Epoch-Scoped Selective Coherence & Decoupled Baselines

To overcome the whole-cache flush cliff on realistic 16–32 KB Tiny L1Ds running bimodal AI & agentic inner-loop workloads, this branch adds lightweight hardware support for **Epoch-Scoped Selective Coherence (`Sluice`)** and decoupled **`MESI+vDTS` / `CHI+vDTS`** baselines:

1. **4-Bit Per-Line `m_hccEpoch` Tag (`src/mem/ruby/slicc_interface/AbstractCacheEntry.hh`, `src/mem/ruby/structures/CacheMemory.{hh,cc}`)**:
   - Adds a 4-bit region/epoch tag per 64B L1D line (+0.78% of L1D data capacity: 32 B on 4 KB L1D, 128 B on 16 KB L1D, 256 B on 32 KB L1D):
     - `0`: Persistent/read-only AI serving tables (weights, CFG DFAs, HNSW graphs, KV prefix blocks) — **never invalidated or flushed by task-scoped CMOs**.
     - `1..14`: Dynamic mutable task/sandbox/DAG epochs.
     - `15` (`0xF`): Sticky wildcard promoted automatically whenever a dirty line is touched across multiple mutable epochs (never demoted on store hits).
   - `CacheMemory::invalidateCleanEntriesByMask(int epoch_mask)` selectively deallocates only clean (`AccessPermission_Maybe_Stale`) entries whose epoch bit is set in `epoch_mask`.
2. **4-Entry PMP-Like VA Persistent-Region Bounds Table & U-Mode CSRs (`src/mem/ruby/system/Sequencer.{hh,cc}`, `src/arch/riscv/regs/misc.hh`, `src/arch/riscv/isa.cc`)**:
   - `CSR_HCC_EPOCH` (`0x805`): Sets active mutable epoch (`bits[3:0]`) and selective CMO bitmask (`bits[31:16]`, default `0xFFFE`).
   - `CSR_HCC_RBASE` (`0x806`) / `CSR_HCC_RLIMIT` (`0x807`): Configures up to 4 inward-64B-rounded VA ranges `[base, limit)` (`slot = val[1:0]`). Any true clean L1D fill (`externalHit`) inside a registered persistent range is automatically tagged `m_hccEpoch = 0` with zero inner-loop instructions; stores never retain epoch `0`.
   - New `HccStats` counters: `invPreservedLines`, `flushSkippedLines`, `epochPersistentFills`, `epochMutableFills` (gated strictly on true `externalHit` L1D misses).
3. **Selective CMO Instructions (`src/mem/request.hh`, `src/arch/riscv/isa/decoder.isa`, `src/mem/ruby/protocol/HCC_Two_Level-L1cache.sm`)**:
   - `hcc.inval.epoch` (`FUNCT12 = 0x012`, `0x0121200f`) and `hcc.flush.epoch` (`FUNCT12 = 0x013`, `0x0131200f`) set `Request::EPOCH_SELECTIVE` alongside `WHOLE_CACHE | RELEASE | STRICT_ORDER`.
   - `hcc.inval.all` (`0x010`) and `hcc.flush.all` (`0x011`) retain full `0xFFFF` masks for backward compatibility and ISCA'20 whole-cache ablations.
4. **Decoupled `bt_mesi_vdts`, `bt_chi_vdts`, `bt_hcc_edts_gwb` & Configurable Tiny L1D (`configs/hcc_dts/big_tiny_mesh.py`)**:
   - Exposes `--tiny-l1d-size {4kB,16kB,32kB,64kB}` and `--tiny-l1d-assoc` (auto: 2-way at 4 KB, 4-way at $\ge 16$ KB) uniformly across `HCC_Two_Level` and `CHI`, plus `bt_mesi_vdts`, `bt_chi_vdts`, and `bt_hcc_edts_gwb`.

---

## 6. `Sluice v2` Multi-Class Epochs & 2030+ Advanced Packaging (`Vera-Rubin / Feynman`-Class)

To eliminate private-stack self-eviction, output-buffer RFO traffic, and cross-chiplet remote-L2 writeback bottlenecks on 2030+ multi-chiplet HBM4E/CoWoS-L superchips, this branch adds four hardware extensions (`--config bt_sluice_v2`) and a symmetric 2030+ packaging/memory framework:

1. **8-Slot Multi-Class VA Region Table (`src/mem/ruby/system/Sequencer.{hh,cc}`)**:
   - Expands the per-Tiny-core VA region table from 4 → **8 entries** (`NUM_HCC_REGION_SLOTS = 8`, 100 B/core) encoding per-slot `target_epoch` (`0..7` in `CSR_HCC_RLIMIT[5:3]`) and `allow_write` (`CSR_HCC_RBASE[3]`, hardware-forced `false` when `target_epoch == 0`):
     - **Epoch `0` (Shared Read-Only):** Immutable serving tables (weights, KV pools, DFAs, HNSW/KG graphs). Clean loads only; stores promote out of Epoch 0.
     - **Epoch `1` (Core-Private Mutable):** Non-escaping per-worker `PrivateWorkerArena` (`TaskDeque`, `ThreadRng`, 4 KB local scratchpad). Matched on both loads and stores; skipped by task-steal CMOs (`mask = 0xFFFC`) and drained on OS context switches (`mask = 0xFFFF`).
     - **Epochs `2..14` (Shared Task/Phase Mutable)** and **Epoch `15` (Sticky Wildcard)**; freshly allocated blocks initialize to distinct sentinel `HCC_EPOCH_UNINIT = 0xFF` so wildcard `15` is never overloaded or demoted on hits or lazy fills.
     - Local store hits (`gwb_store_hit_local`, `gwb_store_norfo_alloc`) pass `externalHit = false` to `writeUniqueCallback` so cross-epoch dirty stores promote properly to sticky wildcard `15`.
     - `hcc_epoch[3:0]` clamps writes of `0`/`15` to shared Epoch `2` (never Epoch `1`), `hcc_epoch[34:32]` selects `rsel` so `csrr` reads any of the 8 `hcc_rbase`/`hcc_rlimit` slots on OS context switch, `setHccPersistBase` atomically invalidates the slot until `setHccPersistLimit` commits, and overlapping slots enforce strict Epoch-0 dominance.
   - Adds `HccStats::epochPrivateFills` and `HccStats::norfoStoreAllocs`.
2. **Clean-Retaining Selective Flush (`G_M -> G_MFLUSH_KEEP -> C`) & In-Flight Eviction Draining (`src/mem/ruby/protocol/HCC_Two_Level-L1cache.sm`, `--enable-clean-retain`)**:
   - Strictly gated on selective `hcc.flush.epoch` (`wfid == 1`); whole-cache `hcc.flush.all` (`wfid == 0`) always evicts `G_M -> G_MFLUSH -> I` for OS/context-switch drains.
   - Tracks in-flight `G_MI` capacity-eviction writeback TBEs (`m_hcc_inflight_evict_wbs`, woken via `trySendRetries()`) so `hcc.flush.{epoch,all}` waits for all evicted dirty lines to receive `WB_Ack` before completing.
3. **Strict 16-bit Word-Aligned No-RFO Partial-Valid Store Allocation (`G_MP` / `G_MP_FILL` / `G_MP_FILL_ST`) (`src/mem/ruby/protocol/HCC_Two_Level-L1cache.sm`, `--enable-norfo`)**:
   - Only word-aligned, word-multiple stores (`isWordAlignedStore`: `(addr & 3) == 0 && size >= 4 && (size & 3) == 0`) allocate into `G_MP`; sub-word (`sb`/`sh`/unaligned) store misses fall back to RFO (`G_IM`), and sub-word store hits to unwritten words of `G_MP` trigger lazy fill (`G_MP -> G_MP_FILL_ST -> G_M`), preserving strict 16-bit word-WriteMask soundness.
   - Partial load hits (`G_Load_PartialHit`) use non-coalescing `readUniqueCallback` to prevent aliased loads to unwritten words from coalescing onto zeroed bytes; lazy load fills (`G_MP_FILL -> G_M`) use `readDirtyFillCallback` to preserve dirty epochs (including sticky wildcard `15`). Zero extra SRAM.
4. **Hardened `UliNetwork` (`src/dev/riscv/uli_network.{hh,cc}`)**:
   - Hardware-latched requester provenance (`pendingRespValid`/`pendingRespDst`/`pendingRespAsid`) on `deliverReq` prevents unprivileged `uli.send_resp` from forging targets; `0x804` returns virtual worker ID (`getVirtualWorkerId`).
   - Supports authentic per-core LRU `vUITT$` simulation (`--vuitt-entries 16|64`, `--vuitt-miss-latency 32`) with `vUittCacheHits`/`vUittCacheMisses` and preemption-NACK self-invalidation, billing 16 B per single-flit vULI packet.
5. **Die-Aware 2-Tier NUMA L2/HBM4E Bank Coloring & OS First-Touch Allocation (`configs/hcc_dts/big_tiny_mesh.py`, `src/sim/{mem_pool,se_workload,process,mem_state}.{hh,cc}`, `src/arch/riscv/tlb.cc`, `src/sim/faults.cc`, `--l2-numa-chiplets`)**:
   - Partitions guest physical RAM into `Pool 0` (`[0, 2 GB)`, globally 64 B-interleaved for shared ELF/`.bss`/`brk` `"heap"` and Epoch-0 tables) plus `Pools 1..C` (`512 MB` per chiplet, 64 B-striped strictly across local L2/HBM4E banks for anonymous `mmap` worker arenas via `MemState::fixupFault()`), halving per-range `SimpleMemory` bandwidth when split so aggregate package bandwidth stays identical to Global.
6. **2028–2030+ Advanced Packaging & Memory Tiers (`--pkg-tier`, `--mem-tier`, `--real-dram-ctrl`)**:
   - `--pkg-tier {mono, cowosl_8c, ucie_20c, c2c_40c}`: CoWoS-L LSI (`8c`), UCIe 2.0 Organic (`20c`), and coherent NVLink-C2C (`40c`).
   - `--mem-tier {hbm4e, c2c_hbm4e, lpddr5x, ddr4}`: Fixed-latency `SimpleMemory` presets (`18 ns / 38 ns / 55 ns / 40 ns`) plus `--real-dram-ctrl` for cycle-accurate gem5 `MemCtrl(HBM_2000_4H_1x64 / LPDDR5_6400_1x16_BG_BL32)` validation.
