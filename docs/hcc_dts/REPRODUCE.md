# Reproducing the ISCA 2020 HCC + DTS Paper (and CHI Comparison) on gem5 v26

This guide provides complete, self-contained instructions to build gem5 v26 with both `HCC_Two_Level` and Arm AMBA 5 `CHI`, cross-compile the 13 RV64GC benchmarks across all four runtime modes, verify correctness, and reproduce the 64-core, task-granularity, and 256-core evaluations.

---

## 1. Prerequisites

### macOS (Apple Silicon / ARM64)
```bash
brew install scons python@3.12 zig protobuf boost
```

### Linux (Ubuntu 22.04 / 24.04)
```bash
sudo apt-get update && sudo apt-get install -y \
    build-essential git m4 scons zlib1g zlib1g-dev \
    libprotobuf-dev protobuf-compiler libprotoc-dev \
    libgoogle-perftools-dev python3-dev python3-venv \
    libboost-all-dev pkg-config
# Install Zig (or riscv64-linux-gnu-g++ / riscv64-unknown-linux-musl-g++) for RV64GC cross-compilation:
# https://ziglang.org/download/
```

---

## 2. Clone and Checkout the Branch

```bash
git clone https://github.com/moyang/gem5.git
cd gem5
git checkout hcc-dts-isca2020
```

---

## 3. Build gem5 (`RISCV_HCC`)

The build configuration [`build_opts/RISCV_HCC`](../../build_opts/RISCV_HCC) enables:
- `USE_RISCV_ISA=y`
- `USE_MULTIPLE_PROTOCOLS=y`
- `RUBY_PROTOCOL_HCC_Two_Level=y`
- `RUBY_PROTOCOL_CHI=y`
- `NUMBER_BITS_PER_SET=256` (supports up to 256-core `HCC_Two_Level` meshes; increase to `1024` if running 256-core `CHI`, which instantiates 256×2 + 32 = 544 `Cache_Controller` machines)

### macOS Build Command
```bash
export PATH="/opt/homebrew/opt/python@3.12/libexec/bin:/opt/homebrew/bin:$PATH"
# Build gem5.fast for full evaluation sweeps (2-3x faster than gem5.opt)
scons -j$(sysctl -n hw.ncpu) build/RISCV_HCC/gem5.fast \
    PYTHON_CONFIG=/opt/homebrew/opt/python@3.12/bin/python3.12-config

# Optional: build gem5.opt for debug traces (--debug-flags=Exec,RubySequencer,SyscallBase)
scons -j$(sysctl -n hw.ncpu) build/RISCV_HCC/gem5.opt \
    PYTHON_CONFIG=/opt/homebrew/opt/python@3.12/bin/python3.12-config
```

### Linux Build Command
```bash
scons -j$(nproc) build/RISCV_HCC/gem5.fast
```

---

## 4. Cross-Compile the 13 Benchmarks (4 Runtime Variants)

The Makefile in `tests/hcc_dts/Makefile` builds 8 static RV64GC Linux binaries (`cilk5_{serial,mesi,hcc,dts}` and `ligra_{serial,mesi,hcc,dts}`) using `zig c++ -target riscv64-linux-musl -mcpu=generic_rv64+m+a+f+d+c -O2 -std=c++17 -static -pthread`:

```bash
make -C tests/hcc_dts -j8
ls -lh tests/hcc_dts/bin/
```

If using a GNU RISC-V cross-compiler instead of Zig, override `RISCV_CXX`:
```bash
make -C tests/hcc_dts RISCV_CXX="riscv64-linux-gnu-g++" -j8
```

---

## 5. Quick Single-Run Sanity Check

Verify that `HCC_Two_Level`, `CHI`, and `UliNetwork` all produce identical outputs on a 16-core (`4×4` mesh) run:

```bash
# Serial Tiny Core baseline
./build/RISCV_HCC/gem5.fast -d m5out/check_serial \
    configs/hcc_dts/big_tiny_mesh.py --config serial_io \
    --mesh-rows 4 --mesh-cols 4 \
    --cmd tests/hcc_dts/bin/cilk5_serial --options "-a mm -n 32 -g 8 -t 1"

# big.TINY with MESI
./build/RISCV_HCC/gem5.fast -d m5out/check_mesi \
    configs/hcc_dts/big_tiny_mesh.py --config bt_mesi \
    --mesh-rows 4 --mesh-cols 4 \
    --cmd tests/hcc_dts/bin/cilk5_mesi --options "-a mm -n 32 -g 8 -t 16"

# big.TINY with Arm AMBA 5 CHI
./build/RISCV_HCC/gem5.fast -d m5out/check_chi \
    configs/hcc_dts/big_tiny_mesh.py --config bt_chi \
    --mesh-rows 4 --mesh-cols 4 \
    --cmd tests/hcc_dts/bin/cilk5_mesi --options "-a mm -n 32 -g 8 -t 16"

# big.TINY with GPU-WB + Direct Task Stealing (ULI)
./build/RISCV_HCC/gem5.fast -d m5out/check_dts_gwb \
    configs/hcc_dts/big_tiny_mesh.py --config bt_hcc_dts_gwb \
    --mesh-rows 4 --mesh-cols 4 \
    --cmd tests/hcc_dts/bin/cilk5_dts --options "-a mm -n 32 -g 8 -t 16"
```

All four commands must print the exact same verification line:
```text
[cilk5-mm] n=32 grain=8 sum=147436.06 checksum=23fec
```

---

## 6. Automated Evaluation Suites (`tests/hcc_dts/scripts/run_eval.py`)

`run_eval.py` dispatches simulations in parallel across host CPU cores, verifies outputs, parses ROI statistics via `parse_stats.py`, and writes a consolidated `results.json`.

### 6.1 Fast Smoke Suite (16-core `4×4` mesh, 6 benchmarks × 10 configs = 60 runs)
```bash
python3 tests/hcc_dts/scripts/run_eval.py \
    --gem5 build/RISCV_HCC/gem5.fast \
    --suite smoke \
    --out eval_out/smoke \
    --workers 8
```

### 6.2 Full 64-Core Evaluation (8×8 mesh, 13 benchmarks × 13 configs = 169 runs)
Reproduces ISCA 2020 Figures 5, 6, 7, 8 and Table IV, plus `o3x8_chi` and `bt_chi`:
```bash
python3 tests/hcc_dts/scripts/run_eval.py \
    --gem5 build/RISCV_HCC/gem5.fast \
    --suite full \
    --out eval_out/eval_64 \
    --workers 12 \
    --timeout 600
```

### 6.3 Task Granularity Sweep (Figure 4, 8×8 mesh, `ligra-tc` across grains 4–128)
```bash
python3 tests/hcc_dts/scripts/run_eval.py \
    --gem5 build/RISCV_HCC/gem5.fast \
    --suite grain \
    --out eval_out/eval_grain \
    --workers 10 \
    --timeout 600
```

### 6.4 256-Core Weak-Scaling Study (Table V, `8×32` mesh, 5 benchmarks × 5 configs = 25 runs)
```bash
python3 tests/hcc_dts/scripts/run_eval.py \
    --gem5 build/RISCV_HCC/gem5.fast \
    --suite scale256 \
    --out eval_out/eval_256 \
    --workers 8 \
    --timeout 1200
```

---

## 7. Parsing Individual ROI `stats.txt` Files

```bash
python3 tests/hcc_dts/scripts/parse_stats.py eval_out/eval_64/cilk5-mm__bt_hcc_dts_gwb/stats.txt
```

`parse_stats.py` automatically selects the first non-empty ROI statistics block emitted by `m5_dump_stats()` (excluding thread creation and post-ROI teardown) and outputs JSON containing:
- `sim_cycles`, `sim_insts`
- `l1d_hit_rate`, `l1d_hit_rate_tiny`
- `inv_ops`, `inv_lines`, `flush_ops`, `flush_lines`, `flush_cycles`
- `exec_breakdown` (`instFetchCycles`, `dataLoadCycles`, `dataStoreCycles`, `atomicCycles`, `flushCycles`, `otherCycles`)
- `network` (Garnet 3.0 `flits_injected`, `packets_injected`, `injected_bytes`, `avg_flit_latency`, `avg_hops`)
- `traffic` (9-category byte breakdown for `HCC_Two_Level`, or 4-channel REQ/SNP/RSP/DAT bytes + `AllocSnoop`/`CompAck`/`ReadShared`/`CleanUnique` counts for `CHI`)
- `uli` (`reqs_sent`, `resps_ack`, `resps_nack`, `avg_oneway_hops`, `avg_oneway_lat`, `avg_rt_lat`, `net_util_pct`, `tiny_int_avg_lat`, `big_int_avg_lat`, `handler_overhead_pct`)

---

## 7. Running 2027 `MinorCPU`, `Zacas`, `vDTS`, and 4-Chiplet UCIe Evaluations (`hcc-vdts-isca2027`)

Check out the `hcc-vdts-isca2027` branch, build `build/RISCV_HCC/gem5.fast`, and compile the standalone benchmark & runtime suite from `https://github.com/moyang/paper-sc3-benchmarks`:

```bash
git checkout hcc-vdts-isca2027
scons -j$(nproc) --ignore-style build/RISCV_HCC/gem5.fast

git clone https://github.com/moyang/paper-sc3-benchmarks.git
make -C paper-sc3-benchmarks -j8
```

### Example 64-Core Commands

```bash
# 1. 64-core Monolithic Arm AMBA 5 CHI + Lock-Free Chase-Lev + RISC-V Zacas (MinorCPU tiny cores)
./build/RISCV_HCC/gem5.fast -d m5out/mono_chi_cl_zacas \
    configs/hcc_dts/big_tiny_mesh.py --config bt_chi --tiny-cpu minor \
    --mesh-rows 8 --mesh-cols 8 \
    --cmd paper-sc3-benchmarks/bin/ligra_chlev_zacas \
    --options "-a bfs -n 4096 -d 8 -g 32 -t 64"

# 2. 64-core Monolithic Scoped HCC + vDTS (MinorCPU tiny cores, 2c vUITT$ hit)
./build/RISCV_HCC/gem5.fast -d m5out/mono_vdts \
    configs/hcc_dts/big_tiny_mesh.py --config bt_hcc_dts_gwb --tiny-cpu minor \
    --mesh-rows 8 --mesh-cols 8 --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ligra_dts_zacas \
    --options "-a bfs -n 4096 -d 8 -g 32 -t 64"

# 3. 64-core 4-Chiplet UCIe 2.0 (20c D2D) with Adaptive-Backoff Chiplet Stealing (K=2: -c 4 -p -2)
./build/RISCV_HCC/gem5.fast -d m5out/c4_vdts_adapt \
    configs/hcc_dts/big_tiny_mesh.py --config bt_hcc_dts_gwb --tiny-cpu minor \
    --mesh-rows 8 --mesh-cols 8 \
    --chiplet-rows 2 --chiplet-cols 2 --ucie-latency 20 --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ligra_dts_zacas \
    --options "-a bfs -n 4096 -d 8 -g 32 -t 64 -c 4 -p -2"

# 4. Virtualization Latency (300c UINTR-class) & Preemption Steal-NACK Stress Test
./build/RISCV_HCC/gem5.fast -d m5out/vdts_uintr_300c \
    configs/hcc_dts/big_tiny_mesh.py --config bt_hcc_dts_gwb --tiny-cpu minor \
    --mesh-rows 8 --mesh-cols 8 --vuli-lookup-latency 300 \
    --preempt-interval 20000 --preempt-duration 5000 \
    --cmd paper-sc3-benchmarks/bin/cilk5_dts_zacas \
    --options "-a cs -n 10000 -g 64 -t 64"
```

---

## 8. Running Sluice Epoch-Scoped Selective Coherence & `AgentLoop-9` AI Inner-Loop Evaluations

The `hcc-vdts-isca2027` branch adds **Sluice** epoch-scoped selective coherence (`--config bt_hcc_edts_gwb`), orthogonal hardware-coherent vDTS baselines (`--config bt_mesi_vdts`, `--config bt_chi_vdts`), and configurable Tiny L1D sizing (`--tiny-l1d-size 4kB|16kB|32kB`) across both `HCC_Two_Level` and `CHI`.

### Build `AgentLoop-9` Benchmarks

```bash
git clone https://github.com/moyang/paper-sc3-benchmarks.git
make -C paper-sc3-benchmarks -j8
# Produces ai_{serial,chlev,wews,vdts,hcc,dts,edts} alongside Cilk-5 and Ligra binaries
```

### Example 64-Core and 256-Core `AgentLoop-9` Commands (16 KB Tiny L1D)

```bash
# 1. Arm AMBA 5 CHI + Chase-Lev + Zacas (16 KB Tiny L1D, MinorCPU)
./build/RISCV_HCC/gem5.fast -d m5out/ai_chi_cl_spectree \
    configs/hcc_dts/big_tiny_mesh.py --config bt_chi --tiny-cpu minor \
    --tiny-l1d-size 16kB --mesh-rows 8 --mesh-cols 8 \
    --cmd paper-sc3-benchmarks/bin/ai_chlev --options "-a spectree -t 64"

# 2. Arm AMBA 5 CHI + WEWS Exponential Backoff (-b 8)
./build/RISCV_HCC/gem5.fast -d m5out/ai_chi_wews_spectree \
    configs/hcc_dts/big_tiny_mesh.py --config bt_chi --tiny-cpu minor \
    --tiny-l1d-size 16kB --mesh-rows 8 --mesh-cols 8 \
    --cmd paper-sc3-benchmarks/bin/ai_wews --options "-a spectree -t 64 -b 8"

# 3. Orthogonal 2-Axis Baselines: CHI+vDTS and MESI+vDTS
./build/RISCV_HCC/gem5.fast -d m5out/ai_chi_vdts_spectree \
    configs/hcc_dts/big_tiny_mesh.py --config bt_chi_vdts --tiny-cpu minor \
    --tiny-l1d-size 16kB --mesh-rows 8 --mesh-cols 8 --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_vdts --options "-a spectree -t 64"

./build/RISCV_HCC/gem5.fast -d m5out/ai_mesi_vdts_spectree \
    configs/hcc_dts/big_tiny_mesh.py --config bt_mesi_vdts --tiny-cpu minor \
    --tiny-l1d-size 16kB --mesh-rows 8 --mesh-cols 8 --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_vdts --options "-a spectree -t 64"

# 4. Sluice Epoch-Scoped Selective Coherence + vDTS (16 KB / 32 KB Tiny L1D)
./build/RISCV_HCC/gem5.fast -d m5out/ai_sluice_spectree \
    configs/hcc_dts/big_tiny_mesh.py --config bt_hcc_edts_gwb --tiny-cpu minor \
    --tiny-l1d-size 16kB --mesh-rows 8 --mesh-cols 8 --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_edts --options "-a spectree -t 64"

# 5. 4-Chiplet UCIe 2.0 (20c D2D) with Adaptive Chiplet Stealing (K=2: -c 4 -p -2)
./build/RISCV_HCC/gem5.fast -d m5out/ai_c4_sluice_moe \
    configs/hcc_dts/big_tiny_mesh.py --config bt_hcc_edts_gwb --tiny-cpu minor \
    --tiny-l1d-size 16kB --mesh-rows 8 --mesh-cols 8 \
    --chiplet-rows 2 --chiplet-cols 2 --ucie-latency 20 --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_edts --options "-a moe -t 64 -c 4 -p -2"

# 6. 256-Core (8x32 Mesh) Sluice Scaling (TimingSimple Tiny Cores, 16 KB L1D)
./build/RISCV_HCC/gem5.fast -d m5out/ai_256c_sluice_moe \
    configs/hcc_dts/big_tiny_mesh.py --config bt_hcc_edts_gwb --tiny-cpu timing \
    --tiny-l1d-size 16kB --mesh-rows 8 --mesh-cols 32 --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_edts --options "-a moe -t 256"
```

All `AgentLoop-9` kernels (`moe`, `spattn`, `spectree`, `xgram`, `inferlet`, `rpcdag`, `hnsw`, `leann`, `graphrag`) print a deterministic 64-bit FNV-1a verification checksum (`checksum=0x...`) that must match bit-for-bit across all coherence and runtime configurations. Inspect `system.ruby.l1_cntrl*.sequencer.hccStats.{invPreservedLines,invLines,epochPersistentFills,epochMutableFills}` in `stats.txt` to observe per-core Epoch-0 preservation.

---

## 9. Running `Sluice v2` & 2030+ CoWoS-L / HBM4E / NVLink-C2C Evaluations

```bash
# 1. 64-core Monolithic Sluice v2 (Multi-Class Ep0+Ep1, G_M->C, No-RFO G_MP, HBM4E, 16 KB L1D)
./build/RISCV_HCC/gem5.fast -d m5out/sluice2_mono_graphrag \
    configs/hcc_dts/big_tiny_mesh.py --config bt_sluice_v2 --tiny-cpu minor \
    --tiny-l1d-size 16kB --mem-tier hbm4e --mesh-rows 8 --mesh-cols 8 \
    --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_sluice2_zacas --options "-a graphrag -t 64"

# 2. 64-core 4-Chiplet CoWoS-L (8c LSI) + Die-Aware NUMA L2 Coloring + HBM4E
./build/RISCV_HCC/gem5.fast -d m5out/sluice2_cowosl_rpcdag \
    configs/hcc_dts/big_tiny_mesh.py --config bt_sluice_v2 --tiny-cpu minor \
    --tiny-l1d-size 16kB --mem-tier hbm4e --mesh-rows 8 --mesh-cols 8 \
    --chiplet-rows 2 --chiplet-cols 2 --pkg-tier cowosl_8c --l2-numa-chiplets \
    --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_sluice2_zacas --options "-a rpcdag -t 64 -c 4 -p -2"

# 3. 64-core 4-Chiplet Arm CHI + Chase-Lev + Zacas on Identical CoWoS-L + NUMA L2 + HBM4E
./build/RISCV_HCC/gem5.fast -d m5out/chi_cowosl_rpcdag \
    configs/hcc_dts/big_tiny_mesh.py --config bt_chi --tiny-cpu minor \
    --tiny-l1d-size 16kB --mem-tier hbm4e --mesh-rows 8 --mesh-cols 8 \
    --chiplet-rows 2 --chiplet-cols 2 --pkg-tier cowosl_8c --l2-numa-chiplets \
    --cmd paper-sc3-benchmarks/bin/ai_chlev_zacas --options "-a rpcdag -t 64 -c 4 -p -2"

# 4. 64-core NVLink-C2C Bridge (40c D2D) + C2C-HBM4E Memory Tier
./build/RISCV_HCC/gem5.fast -d m5out/sluice2_c2c_moe \
    configs/hcc_dts/big_tiny_mesh.py --config bt_sluice_v2 --tiny-cpu minor \
    --tiny-l1d-size 16kB --mem-tier c2c_hbm4e --mesh-rows 8 --mesh-cols 8 \
    --chiplet-rows 2 --chiplet-cols 2 --pkg-tier c2c_40c --l2-numa-chiplets \
    --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_sluice2_zacas --options "-a moe -t 64 -c 4 -p -2"

# 5. 256-Core 4-Chiplet CoWoS-L Sluice v2 Scaling (8x32 Mesh, 16 KB L1D, HBM4E)
./build/RISCV_HCC/gem5.fast -d m5out/sluice2_256c_cowosl_moe \
    configs/hcc_dts/big_tiny_mesh.py --config bt_sluice_v2 --tiny-cpu timing \
    --tiny-l1d-size 16kB --mem-tier hbm4e --mesh-rows 8 --mesh-cols 32 \
    --chiplet-rows 2 --chiplet-cols 2 --pkg-tier cowosl_8c --l2-numa-chiplets \
    --vuli-lookup-latency 2 \
    --cmd paper-sc3-benchmarks/bin/ai_sluice2_zacas --options "-a moe -t 256 -c 4 -p -2"
```

Inspect `system.ruby.l1_cntrl*.sequencer.hcc.{flushSkippedLines,invPreservedLines,norfoStoreAllocs,epochPrivateFills,epochPersistentFills}` in `stats.txt` to verify Epoch-0 preservation, Epoch-1 flush skipping, and No-RFO `G_MP` store allocations.

