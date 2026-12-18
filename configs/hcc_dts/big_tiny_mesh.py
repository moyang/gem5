#!/usr/bin/env python3
"""
big.TINY Manycore System Simulation Configuration for gem5 v26

Supports both the ISCA 2020 monolithic big.TINY architectures and the
2027 extensions:
  - RISC-V Zacas (amocas.w/d) remote atomic CAS at L2 / CHI HN-F
  - Pipelined 4-stage in-order Tiny cores (RiscvMinorCPU) alongside
    legacy TimingSimpleCPU for direct microarchitecture comparison
  - Virtualized, ASID-checked vDTS (vUITT / AIA / UINTR-class latency &
    OS preemption NACK modeling)
  - Symmetric multi-chiplet UCIe die-to-die package modeling across both
    Garnet 3.0 coherence traffic (HCC_Two_Level and Arm AMBA 5 CHI) and
    the vULI task-stealing interconnect.
"""

import argparse
import math
import os
import shlex
import sys

import m5
from m5.objects import *

# Ensure configs/ is on sys.path for CHI_config imports
CONFIGS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CONFIGS_ROOT not in sys.path:
    sys.path.insert(0, CONFIGS_ROOT)


def make_big_o3_cpu(cpu_id, clk_domain):
    """Big Core: 4-way O3, 16-entry LQ/SQ, 128 PhysReg, 128 ROB."""
    cpu = RiscvO3CPU(
        cpu_id=cpu_id,
        clk_domain=clk_domain,
        fetchWidth=4,
        decodeWidth=4,
        renameWidth=4,
        dispatchWidth=4,
        issueWidth=4,
        wbWidth=4,
        commitWidth=4,
        squashWidth=4,
        LQEntries=16,
        SQEntries=16,
        numPhysIntRegs=128,
        numPhysFloatRegs=128,
        numROBEntries=128,
    )
    cpu.createInterruptController()
    return cpu


def make_tiny_io_cpu(cpu_id, clk_domain, tiny_cpu_type="timing"):
    """
    Tiny Core:
      - 'minor'  : 2027 single-issue 4-stage pipelined in-order RISC-V core
                   (RiscvMinorCPU, 1-wide fetch/decode/issue/commit, 4-entry SB)
      - 'timing' : legacy blocking single-issue in-order core (TimingSimpleCPU)
    """
    if tiny_cpu_type == "minor":
        cpu = RiscvMinorCPU(
            cpu_id=cpu_id,
            clk_domain=clk_domain,
            decodeInputWidth=1,
            executeInputWidth=1,
            executeIssueLimit=1,
            executeCommitLimit=1,
            executeMemoryIssueLimit=1,
            executeMemoryCommitLimit=1,
            executeLSQStoreBufferSize=4,
            executeLSQTransfersQueueSize=2,
        )
    else:
        cpu = RiscvTimingSimpleCPU(
            cpu_id=cpu_id,
            clk_domain=clk_domain,
        )
    cpu.createInterruptController()
    return cpu


def compute_placement(
    config, num_rows, num_cols, chiplet_rows=1, chiplet_cols=1
):
    """
    Returns (num_big, num_tiny, core_router_ids, is_big_list, l2_router_ids).

    Monolithic (chiplet_rows == 1 and chiplet_cols == 1):
      Matches Figure 1 of ISCA 2020: big cores, L2/HN-F banks, and DRAM/SN-F
      controllers sit along the bottom row (row = num_rows - 1).

    Multi-chiplet (e.g., 2x2 chiplets on 8x8 or 8x32):
      Symmetric per-chiplet placement: each chiplet owns a contiguous slice of
      worker IDs starting with its local Big core (so core 0 is always Big core 0
      and worker_id // cores_per_chiplet == chiplet_id), plus an equal share of
      L2/HN-F banks and DRAM/SN-F channels along its local bottom edge.
    """
    bottom_row = num_rows - 1
    num_chiplets = chiplet_rows * chiplet_cols

    # L2 / Dir / HN-F / SN-F bank router placement (always num_cols banks total)
    if num_chiplets == 1:
        l2_router_ids = [bottom_row * num_cols + i for i in range(num_cols)]
    else:
        assert (
            num_rows % chiplet_rows == 0 and num_cols % chiplet_cols == 0
        ), "Mesh dimensions must be divisible by chiplet grid"
        assert (
            num_cols % num_chiplets == 0
        ), "num_cols must be divisible by total number of chiplets"
        chip_h = num_rows // chiplet_rows
        chip_w = num_cols // chiplet_cols
        banks_per_chip = num_cols // num_chiplets
        l2_router_ids = []
        for cr in range(chiplet_rows):
            for cc in range(chiplet_cols):
                local_bot = (cr + 1) * chip_h - 1
                step = max(1, chip_w // banks_per_chip)
                for b in range(banks_per_chip):
                    c = cc * chip_w + min(chip_w - 1, b * step)
                    l2_router_ids.append(local_bot * num_cols + c)

    if config == "serial_io":
        return 0, 1, [l2_router_ids[0]], [False], l2_router_ids
    if config == "o3x1":
        return 1, 0, [l2_router_ids[0]], [True], l2_router_ids
    if config == "o3x4":
        if num_chiplets == 1:
            step = max(1, num_cols // 4)
            routers = [bottom_row * num_cols + i * step for i in range(4)]
        else:
            chip_h = num_rows // chiplet_rows
            chip_w = num_cols // chiplet_cols
            routers = []
            for cr in range(chiplet_rows):
                for cc in range(chiplet_cols):
                    local_bot = (cr + 1) * chip_h - 1
                    routers.append(local_bot * num_cols + cc * chip_w)
        return len(routers), 0, routers, [True] * len(routers), l2_router_ids
    if config in ("o3x8", "o3x8_chi"):
        if num_chiplets == 1:
            routers = [bottom_row * num_cols + i for i in range(min(8, num_cols))]
        else:
            routers = l2_router_ids[: min(8, len(l2_router_ids))]
        return len(routers), 0, routers, [True] * len(routers), l2_router_ids

    # big.TINY placement
    total_cores = num_rows * num_cols
    if num_chiplets == 1:
        num_big = 4
        num_tiny = total_cores - num_big
        step = num_cols // num_big
        big_routers = [bottom_row * num_cols + i * step for i in range(num_big)]
        big_set = set(big_routers)
        tiny_routers = [r for r in range(total_cores) if r not in big_set]
        core_router_ids = big_routers + tiny_routers
        is_big_list = [True] * num_big + [False] * num_tiny
        return num_big, num_tiny, core_router_ids, is_big_list, l2_router_ids

    # Multi-chiplet symmetric big.TINY: 1 Big core per chiplet (total 4 on 2x2)
    chip_h = num_rows // chiplet_rows
    chip_w = num_cols // chiplet_cols
    core_router_ids = []
    is_big_list = []
    num_big = 0
    num_tiny = 0
    for cr in range(chiplet_rows):
        for cc in range(chiplet_cols):
            local_bot = (cr + 1) * chip_h - 1
            big_rtr = local_bot * num_cols + cc * chip_w
            core_router_ids.append(big_rtr)
            is_big_list.append(True)
            num_big += 1
            for r in range(cr * chip_h, (cr + 1) * chip_h):
                for c in range(cc * chip_w, (cc + 1) * chip_w):
                    rtr = r * num_cols + c
                    if rtr != big_rtr:
                        core_router_ids.append(rtr)
                        is_big_list.append(False)
                        num_tiny += 1
    return num_big, num_tiny, core_router_ids, is_big_list, l2_router_ids


def build_garnet_mesh_links(
    network,
    num_rows,
    num_cols,
    link_latency,
    router_latency,
    ext_bindings,
    chiplet_rows=1,
    chiplet_cols=1,
    ucie_latency=0,
):
    """
    Build an R x C Garnet 3.0 2D mesh with strict XY routing (East/West link
    weight = 1, North/South link weight = 2). Links crossing a chiplet
    boundary incur link_latency + ucie_latency cycles (UCIe die-to-die bridge).
    """
    num_routers = num_rows * num_cols
    chip_h = max(1, num_rows // max(1, chiplet_rows))
    chip_w = max(1, num_cols // max(1, chiplet_cols))

    routers = [
        GarnetRouter(router_id=i, latency=router_latency)
        for i in range(num_routers)
    ]
    network.routers = routers

    link_count = 0
    ext_links = []
    for cntrl, router_id in ext_bindings:
        ext_links.append(
            GarnetExtLink(
                link_id=link_count,
                ext_node=cntrl,
                int_node=routers[router_id],
                latency=link_latency,
            )
        )
        link_count += 1
    network.ext_links = ext_links

    int_links = []
    # East/West links (weight = 1 for XY routing)
    for row in range(num_rows):
        for col in range(num_cols):
            if col + 1 < num_cols:
                east_out = col + row * num_cols
                west_in = (col + 1) + row * num_cols
                crosses = (col // chip_w) != ((col + 1) // chip_w)
                lat = link_latency + (ucie_latency if crosses else 0)
                int_links.append(
                    GarnetIntLink(
                        link_id=link_count,
                        src_node=routers[east_out],
                        dst_node=routers[west_in],
                        src_outport="East",
                        dst_inport="West",
                        latency=lat,
                        weight=1,
                    )
                )
                link_count += 1
                int_links.append(
                    GarnetIntLink(
                        link_id=link_count,
                        src_node=routers[west_in],
                        dst_node=routers[east_out],
                        src_outport="West",
                        dst_inport="East",
                        latency=lat,
                        weight=1,
                    )
                )
                link_count += 1

    # North/South links (weight = 2 for XY routing)
    for col in range(num_cols):
        for row in range(num_rows):
            if row + 1 < num_rows:
                north_out = col + row * num_cols
                south_in = col + (row + 1) * num_cols
                crosses = (row // chip_h) != ((row + 1) // chip_h)
                lat = link_latency + (ucie_latency if crosses else 0)
                int_links.append(
                    GarnetIntLink(
                        link_id=link_count,
                        src_node=routers[north_out],
                        dst_node=routers[south_in],
                        src_outport="North",
                        dst_inport="South",
                        latency=lat,
                        weight=2,
                    )
                )
                link_count += 1
                int_links.append(
                    GarnetIntLink(
                        link_id=link_count,
                        src_node=routers[south_in],
                        dst_node=routers[north_out],
                        src_outport="South",
                        dst_inport="North",
                        latency=lat,
                        weight=2,
                    )
                )
                link_count += 1

    network.int_links = int_links
    network.num_rows = num_rows
    network.netifs = [
        GarnetNetworkInterface(id=i) for i in range(len(ext_links))
    ]

    # Garnet 3.0 requires NetworkBridges on internal and external links
    for intLink in network.int_links:
        intLink.src_net_bridge = NetworkBridge(
            link=intLink.network_link,
            vtype="OBJECT_LINK",
            width=intLink.src_node.width,
        )
        intLink.src_cred_bridge = NetworkBridge(
            link=intLink.credit_link,
            vtype="LINK_OBJECT",
            width=intLink.src_node.width,
        )
        intLink.dst_net_bridge = NetworkBridge(
            link=intLink.network_link,
            vtype="LINK_OBJECT",
            width=intLink.dst_node.width,
        )
        intLink.dst_cred_bridge = NetworkBridge(
            link=intLink.credit_link,
            vtype="OBJECT_LINK",
            width=intLink.dst_node.width,
        )

    for extLink in network.ext_links:
        extLink.ext_net_bridge = [
            NetworkBridge(
                link=extLink.network_links[0],
                vtype="OBJECT_LINK",
                width=extLink.width,
            ),
            NetworkBridge(
                link=extLink.network_links[1],
                vtype="LINK_OBJECT",
                width=extLink.width,
            ),
        ]
        extLink.ext_cred_bridge = [
            NetworkBridge(
                link=extLink.credit_links[0],
                vtype="LINK_OBJECT",
                width=extLink.width,
            ),
            NetworkBridge(
                link=extLink.credit_links[1],
                vtype="OBJECT_LINK",
                width=extLink.width,
            ),
        ]
        extLink.int_net_bridge = [
            NetworkBridge(
                link=extLink.network_links[0],
                vtype="LINK_OBJECT",
                width=extLink.int_node.width,
            ),
            NetworkBridge(
                link=extLink.network_links[1],
                vtype="OBJECT_LINK",
                width=extLink.int_node.width,
            ),
        ]
        extLink.int_cred_bridge = [
            NetworkBridge(
                link=extLink.credit_links[0],
                vtype="OBJECT_LINK",
                width=extLink.int_node.width,
            ),
            NetworkBridge(
                link=extLink.credit_links[1],
                vtype="LINK_OBJECT",
                width=extLink.int_node.width,
            ),
        ]


def make_mem_params(mem_tier, split_numa=False):
    """Return (latency_str, bandwidth_str) for 2030+ SimpleMemory tier presets.
    When split_numa=True (2 ranges sharing each physical channel), halves per-range
    bandwidth so aggregate package memory bandwidth stays strictly equal to Global.
    """
    presets = {
        "hbm4e":     ("18ns", 256),  # Low-latency HBM4E SimpleMemory model
        "c2c_hbm4e": ("38ns", 225),  # NVLink-C2C + HBM4E SimpleMemory model
        "lpddr5x":   ("55ns", 128),  # LPDDR5X SOCAMM2 SimpleMemory model
        "ddr4":      ("40ns", 2),    # Legacy DDR4 channel baseline
    }
    lat, bw = presets[mem_tier]
    if split_numa:
        bw = max(1, bw // 2)
    return lat, f"{bw}GB/s"


def make_mem_ctrl(addr_range, mem_tier, mem_lat, mem_bw, use_real_dram=False):
    """Create either SimpleMemory (default) or cycle-accurate MemCtrl(HBM_2000/LPDDR5_6400)."""
    if use_real_dram:
        if mem_tier == "lpddr5x":
            dram = LPDDR5_6400_1x16_BG_BL32(range=addr_range)
        else:
            dram = HBM_2000_4H_1x64(range=addr_range)
        return MemCtrl(dram=dram)
    return SimpleMemory(range=addr_range, latency=mem_lat, bandwidth=mem_bw)


def build_hcc_ruby(
    system, cpus, is_big_list, core_router_ids, l2_router_ids, tiny_mode, args
):
    """Build HCC_Two_Level Ruby memory system on Garnet 3.0 mesh."""
    num_rows = args.mesh_rows
    num_cols = args.mesh_cols
    num_l2 = len(l2_router_ids)
    num_dirs = len(l2_router_ids)
    l2_bits = int(math.log2(num_l2))
    block_size_bits = int(math.log2(args.cacheline_size))
    num_chiplets = args.chiplet_rows * args.chiplet_cols
    use_numa = args.l2_numa_chiplets and num_chiplets > 1
    numa_chip_bits = int(math.log2(num_chiplets)) if use_numa else 0
    numa_local_base = system.mem_ranges[1].start if use_numa else 0
    numa_chip_shift = int(math.log2(system.mem_ranges[1].size())) if use_numa else 29
    mem_lat, mem_bw = make_mem_params(args.mem_tier, split_numa=use_numa)

    ruby_system = RubySystem()
    ruby_system.block_size_bytes = args.cacheline_size
    ruby_system.number_of_virtual_networks = 3
    ruby_system.clk_domain = system.clk_domain
    system.ruby = ruby_system

    network = GarnetNetwork(
        ruby_system=ruby_system,
        number_of_virtual_networks=3,
        control_msg_size=8,
        ni_flit_size=16,
        vcs_per_vnet=4,
        routing_algorithm=1,  # Table-based XY via link weights
    )
    ruby_system.network = network

    l1_cntrls = []
    l2_cntrls = []
    dir_cntrls = []
    ext_bindings = []

    for i, (cpu, is_big, router_id) in enumerate(
        zip(cpus, is_big_list, core_router_ids)
    ):
        coherence_mode = 0 if is_big else tiny_mode
        l1_size = "64kB" if is_big else args.tiny_l1d_size
        l1_assoc = 2 if is_big else args.tiny_l1d_assoc

        l1i_cache = RubyCache(
            size=l1_size,
            assoc=l1_assoc,
            start_index_bit=block_size_bits,
            is_icache=True,
            dataAccessLatency=1,
            tagAccessLatency=1,
        )
        l1d_cache = RubyCache(
            size=l1_size,
            assoc=l1_assoc,
            start_index_bit=block_size_bits,
            is_icache=False,
            dataAccessLatency=1,
            tagAccessLatency=1,
        )
        prefetcher = RubyPrefetcher(block_size=args.cacheline_size)

        l1_cntrl = HCC_Two_Level_L1Cache_Controller(
            version=i,
            L1Icache=l1i_cache,
            L1Dcache=l1d_cache,
            l2_select_num_bits=l2_bits,
            coherence_mode=coherence_mode,
            enable_clean_retain_flush=(
                (not is_big) and (coherence_mode == 3) and args.enable_clean_retain
            ),
            enable_norfo_store=(
                (not is_big) and (coherence_mode == 3) and args.enable_norfo
            ),
            numa_local_base=numa_local_base,
            numa_chiplet_bits=numa_chip_bits,
            numa_chiplet_low_bit=numa_chip_shift,
            l1_request_latency=1,
            l1_response_latency=1,
            to_l2_latency=1,
            send_evictions=is_big,
            prefetcher=prefetcher,
            ruby_system=ruby_system,
            clk_domain=cpu.clk_domain,
            transitions_per_cycle=16,
            number_of_TBEs=256,
            enable_prefetch=False,
        )

        cpu_seq = RubySequencer(
            version=i,
            dcache=l1d_cache,
            clk_domain=cpu.clk_domain,
            ruby_system=ruby_system,
            hcc_coherence_mode=coherence_mode,
            max_outstanding_requests=32 if is_big else 16,
            deadlock_threshold=5000000,
        )
        l1_cntrl.sequencer = cpu_seq
        setattr(ruby_system, f"l1_cntrl{i}", l1_cntrl)

        l1_cntrl.mandatoryQueue = MessageBuffer()
        l1_cntrl.optionalQueue = MessageBuffer()
        l1_cntrl.requestFromL1Cache = MessageBuffer()
        l1_cntrl.requestFromL1Cache.out_port = network.in_port
        l1_cntrl.responseFromL1Cache = MessageBuffer()
        l1_cntrl.responseFromL1Cache.out_port = network.in_port
        l1_cntrl.unblockFromL1Cache = MessageBuffer()
        l1_cntrl.unblockFromL1Cache.out_port = network.in_port
        l1_cntrl.requestToL1Cache = MessageBuffer()
        l1_cntrl.requestToL1Cache.in_port = network.out_port
        l1_cntrl.responseToL1Cache = MessageBuffer()
        l1_cntrl.responseToL1Cache.in_port = network.out_port

        cpu_seq.connectCpuPorts(cpu)
        l1_cntrls.append(l1_cntrl)
        ext_bindings.append((l1_cntrl, router_id))

    # Shared banked L2 cache (512KB per bank, 8-way)
    l2_index_start = block_size_bits + l2_bits
    for i, rtr_id in enumerate(l2_router_ids):
        l2_cache = RubyCache(
            size=args.l2_bank_size,
            assoc=8,
            start_index_bit=l2_index_start,
            dataAccessLatency=4,
            tagAccessLatency=2,
        )
        l2_cntrl = HCC_Two_Level_L2Cache_Controller(
            version=i,
            L2cache=l2_cache,
            l2_request_latency=2,
            l2_response_latency=2,
            to_l1_latency=1,
            transitions_per_cycle=32,
            number_of_TBEs=512,
            ruby_system=ruby_system,
        )
        setattr(ruby_system, f"l2_cntrl{i}", l2_cntrl)

        l2_cntrl.DirRequestFromL2Cache = MessageBuffer()
        l2_cntrl.DirRequestFromL2Cache.out_port = network.in_port
        l2_cntrl.L1RequestFromL2Cache = MessageBuffer()
        l2_cntrl.L1RequestFromL2Cache.out_port = network.in_port
        l2_cntrl.responseFromL2Cache = MessageBuffer()
        l2_cntrl.responseFromL2Cache.out_port = network.in_port
        l2_cntrl.unblockToL2Cache = MessageBuffer()
        l2_cntrl.unblockToL2Cache.in_port = network.out_port
        l2_cntrl.L1RequestToL2Cache = MessageBuffer()
        l2_cntrl.L1RequestToL2Cache.in_port = network.out_port
        l2_cntrl.responseToL2Cache = MessageBuffer()
        l2_cntrl.responseToL2Cache.in_port = network.out_port

        l2_cntrls.append(l2_cntrl)
        ext_bindings.append((l2_cntrl, rtr_id))

    # Banked Directory + Main Memory Controllers
    dir_bits = int(math.log2(num_dirs))
    shared_range = system.mem_ranges[0]
    mem_cntrls = []
    dir_ver = 0
    for i, rtr_id in enumerate(l2_router_ids):
        addr_range = AddrRange(
            shared_range.start,
            size=shared_range.size(),
            intlvHighBit=block_size_bits + dir_bits - 1,
            intlvBits=dir_bits,
            intlvMatch=i,
        )
        dir_cntrl = HCC_Two_Level_Directory_Controller(
            version=dir_ver,
            directory=RubyDirectoryMemory(
                addr_ranges=[addr_range], block_size=args.cacheline_size
            ),
            ruby_system=ruby_system,
            directory_latency=1,
            to_mem_ctrl_latency=1,
            transitions_per_cycle=32,
        )
        dir_cntrl.addr_ranges = [addr_range]
        dir_cntrl.requestToDir = MessageBuffer()
        dir_cntrl.requestToDir.in_port = network.out_port
        dir_cntrl.responseToDir = MessageBuffer()
        dir_cntrl.responseToDir.in_port = network.out_port
        dir_cntrl.responseFromDir = MessageBuffer()
        dir_cntrl.responseFromDir.out_port = network.in_port
        dir_cntrl.requestToMemory = MessageBuffer()
        dir_cntrl.responseFromMemory = MessageBuffer()
        setattr(ruby_system, f"dir_cntrl{dir_ver}", dir_cntrl)

        mem_ctrl = make_mem_ctrl(
            addr_range, args.mem_tier, mem_lat, mem_bw, args.real_dram_ctrl
        )
        dir_cntrl.memory_out_port = mem_ctrl.port
        mem_cntrls.append(mem_ctrl)

        dir_cntrls.append(dir_cntrl)
        ext_bindings.append((dir_cntrl, rtr_id))
        dir_ver += 1

    if use_numa:
        banks_per_chip = num_l2 // num_chiplets
        local_bits = int(math.log2(banks_per_chip))
        for i, rtr_id in enumerate(l2_router_ids):
            chip_id = i // banks_per_chip
            local_idx = i % banks_per_chip
            chip_range = system.mem_ranges[1 + chip_id]
            loc_addr_range = AddrRange(
                chip_range.start,
                size=chip_range.size(),
                intlvHighBit=block_size_bits + local_bits - 1,
                intlvBits=local_bits,
                intlvMatch=local_idx,
            )
            dir_cntrl = HCC_Two_Level_Directory_Controller(
                version=dir_ver,
                directory=RubyDirectoryMemory(
                    addr_ranges=[loc_addr_range], block_size=args.cacheline_size
                ),
                ruby_system=ruby_system,
                directory_latency=1,
                to_mem_ctrl_latency=1,
                transitions_per_cycle=32,
            )
            dir_cntrl.addr_ranges = [loc_addr_range]
            dir_cntrl.requestToDir = MessageBuffer()
            dir_cntrl.requestToDir.in_port = network.out_port
            dir_cntrl.responseToDir = MessageBuffer()
            dir_cntrl.responseToDir.in_port = network.out_port
            dir_cntrl.responseFromDir = MessageBuffer()
            dir_cntrl.responseFromDir.out_port = network.in_port
            dir_cntrl.requestToMemory = MessageBuffer()
            dir_cntrl.responseFromMemory = MessageBuffer()
            setattr(ruby_system, f"dir_cntrl{dir_ver}", dir_cntrl)

            mem_ctrl = make_mem_ctrl(
                loc_addr_range, args.mem_tier, mem_lat, mem_bw, args.real_dram_ctrl
            )
            dir_cntrl.memory_out_port = mem_ctrl.port
            mem_cntrls.append(mem_ctrl)

            dir_cntrls.append(dir_cntrl)
            ext_bindings.append((dir_cntrl, rtr_id))
            dir_ver += 1

    system.mem_ctrls = mem_cntrls

    build_garnet_mesh_links(
        network=network,
        num_rows=num_rows,
        num_cols=num_cols,
        link_latency=1,
        router_latency=1,
        ext_bindings=ext_bindings,
        chiplet_rows=args.chiplet_rows,
        chiplet_cols=args.chiplet_cols,
        ucie_latency=args.ucie_latency,
    )

    ruby_system.num_of_sequencers = len(cpus)
    ruby_system.sys_port_proxy = RubyPortProxy(ruby_system=ruby_system)
    system.system_port = ruby_system.sys_port_proxy.in_ports


def build_chi_ruby(
    system, cpus, is_big_list, core_router_ids, l2_router_ids, args
):
    """
    Build gem5's production Arm AMBA 5 CHI coherence protocol on the exact
    same big.TINY monolithic or multi-chiplet Garnet 3.0 mesh topology.
    """
    from ruby import CHI_config

    num_rows = args.mesh_rows
    num_cols = args.mesh_cols
    num_hnf = len(l2_router_ids)
    num_snf = len(l2_router_ids)
    block_size_bits = int(math.log2(args.cacheline_size))

    ruby_system = RubySystem()
    ruby_system.block_size_bytes = args.cacheline_size
    ruby_system.number_of_virtual_networks = 4
    ruby_system.clk_domain = system.clk_domain
    system.ruby = ruby_system

    network = GarnetNetwork(
        ruby_system=ruby_system,
        number_of_virtual_networks=4,
        control_msg_size=8,
        ni_flit_size=16,
        vcs_per_vnet=4,
        routing_algorithm=1,  # Table-based XY via link weights
    )
    ruby_system.network = network

    CHI_config.NoC_Params.network = "garnet"
    CHI_config.NoC_Params.data_width = 64
    CHI_config.NoC_Params.cntrl_msg_size = 8

    ext_bindings = []
    rnfs = []
    all_sequencers = []

    for i, (cpu, is_big, router_id) in enumerate(
        zip(cpus, is_big_list, core_router_ids)
    ):
        l1_size = "64kB" if is_big else args.tiny_l1d_size
        l1_assoc = 2 if is_big else args.tiny_l1d_assoc

        class CustomL1I(RubyCache):
            size = l1_size
            assoc = l1_assoc
            dataAccessLatency = 1
            tagAccessLatency = 1

        class CustomL1D(RubyCache):
            size = l1_size
            assoc = l1_assoc
            dataAccessLatency = 1
            tagAccessLatency = 1

        rnf = CHI_config.CHI_RNF(
            [cpu],
            ruby_system,
            CustomL1I,
            CustomL1D,
            args.cacheline_size,
        )
        for c in rnf.getAllControllers():
            c.data_channel_size = 64
            c.number_of_TBEs = 32
            c.number_of_repl_TBEs = 32
            c.number_of_snoop_TBEs = 16
            ext_bindings.append((c, router_id))
        for seq_wrap in rnf.getSequencers():
            seq_wrap.inst_seq.deadlock_threshold = 5000000
            seq_wrap.data_seq.deadlock_threshold = 5000000
            seq_wrap.connectCpuPorts(cpu)
            all_sequencers.extend([seq_wrap.inst_seq, seq_wrap.data_seq])
        setattr(ruby_system, f"rnf_{i}", rnf)
        rnfs.append(rnf)

    # Shared banked HN-F L2 cache (512KB per bank, 8-way)
    num_chiplets = args.chiplet_rows * args.chiplet_cols
    use_numa = args.l2_numa_chiplets and num_chiplets > 1
    mem_lat, mem_bw = make_mem_params(args.mem_tier, split_numa=use_numa)
    hnf_list = list(range(num_hnf))
    if use_numa:
        llc_bits = int(math.log2(num_hnf))
        numa_bit = block_size_bits + llc_bits - 1
        banks_per_chip = num_hnf // num_chiplets
        local_bits = int(math.log2(banks_per_chip))
        shared_r = system.mem_ranges[0]
        CHI_config.CHI_HNF._addr_ranges = {}
        for i in hnf_list:
            chip_id = i // banks_per_chip
            local_idx = i % banks_per_chip
            chip_r = system.mem_ranges[1 + chip_id]
            r_shared = AddrRange(
                shared_r.start,
                size=shared_r.size(),
                intlvHighBit=numa_bit,
                intlvBits=llc_bits,
                intlvMatch=i,
            )
            r_local = AddrRange(
                chip_r.start,
                size=chip_r.size(),
                intlvHighBit=block_size_bits + local_bits - 1,
                intlvBits=local_bits,
                intlvMatch=local_idx,
            )
            CHI_config.CHI_HNF._addr_ranges[i] = ([r_shared, r_local], numa_bit)
    else:
        CHI_config.CHI_HNF.createAddrRanges(
            system.mem_ranges, args.cacheline_size, hnf_list
        )

    class CustomHNFCache(RubyCache):
        size = args.l2_bank_size
        assoc = 8
        dataAccessLatency = 4
        tagAccessLatency = 2

    hnfs = []
    hnf_cntrls = []
    for i, rtr_id in enumerate(l2_router_ids):
        hnf = CHI_config.CHI_HNF(i, ruby_system, CustomHNFCache, None)
        c = hnf.getAllControllers()[0]
        c.data_channel_size = 64
        c.number_of_TBEs = 128
        c.number_of_repl_TBEs = 64
        c.transitions_per_cycle = 32
        setattr(ruby_system, f"hnf_{i}", hnf)
        hnfs.append(hnf)
        hnf_cntrls.append(c)
        ext_bindings.append((c, rtr_id))

    # Banked SN-F DRAM/HBM4E controllers
    snf_bits = int(math.log2(num_snf))
    shared_range = system.mem_ranges[0]
    mem_cntrls = []
    snf_cntrls = []
    snf_idx = 0
    for i, rtr_id in enumerate(l2_router_ids):
        addr_range = AddrRange(
            shared_range.start,
            size=shared_range.size(),
            intlvHighBit=block_size_bits + snf_bits - 1,
            intlvBits=snf_bits,
            intlvMatch=i,
        )
        mem_ctrl = make_mem_ctrl(
            addr_range, args.mem_tier, mem_lat, mem_bw, args.real_dram_ctrl
        )
        mem_cntrls.append(mem_ctrl)
        snf = CHI_config.CHI_SNF_MainMem(ruby_system, None, mem_ctrl)
        c = snf.getAllControllers()[0]
        c.data_channel_size = 64
        c.transitions_per_cycle = 32
        setattr(ruby_system, f"snf_{snf_idx}", snf)
        snf_cntrls.append(c)
        ext_bindings.append((c, rtr_id))
        snf_idx += 1

    if use_numa:
        banks_per_chip = num_snf // num_chiplets
        local_bits = int(math.log2(banks_per_chip))
        for i, rtr_id in enumerate(l2_router_ids):
            chip_id = i // banks_per_chip
            local_idx = i % banks_per_chip
            chip_r = system.mem_ranges[1 + chip_id]
            loc_addr_range = AddrRange(
                chip_r.start,
                size=chip_r.size(),
                intlvHighBit=block_size_bits + local_bits - 1,
                intlvBits=local_bits,
                intlvMatch=local_idx,
            )
            mem_ctrl = make_mem_ctrl(
                loc_addr_range, args.mem_tier, mem_lat, mem_bw, args.real_dram_ctrl
            )
            mem_cntrls.append(mem_ctrl)
            snf = CHI_config.CHI_SNF_MainMem(ruby_system, None, mem_ctrl)
            c = snf.getAllControllers()[0]
            c.data_channel_size = 64
            c.transitions_per_cycle = 32
            setattr(ruby_system, f"snf_{snf_idx}", snf)
            snf_cntrls.append(c)
            ext_bindings.append((c, rtr_id))
            snf_idx += 1

    system.mem_ctrls = mem_cntrls

    for rnf in rnfs:
        rnf.setDownstream(hnf_cntrls)
    for hnf in hnfs:
        hnf.setDownstream(snf_cntrls)

    build_garnet_mesh_links(
        network=network,
        num_rows=num_rows,
        num_cols=num_cols,
        link_latency=1,
        router_latency=1,
        ext_bindings=ext_bindings,
        chiplet_rows=args.chiplet_rows,
        chiplet_cols=args.chiplet_cols,
        ucie_latency=args.ucie_latency,
    )

    ruby_system.num_of_sequencers = len(all_sequencers)
    ruby_system.sys_port_proxy = RubyPortProxy(ruby_system=ruby_system)
    system.system_port = ruby_system.sys_port_proxy.in_ports


def main():
    parser = argparse.ArgumentParser(
        description="big.TINY HCC/vDTS/MESI/CHI Simulation Runner"
    )
    parser.add_argument(
        "--config",
        required=True,
        choices=[
            "serial_io",
            "o3x1",
            "o3x4",
            "o3x8",
            "o3x8_chi",
            "bt_mesi",
            "bt_mesi_vdts",
            "bt_chi",
            "bt_chi_vdts",
            "bt_hcc_dnv",
            "bt_hcc_gwt",
            "bt_hcc_gwb",
            "bt_hcc_dts_dnv",
            "bt_hcc_dts_gwt",
            "bt_hcc_dts_gwb",
            "bt_hcc_edts_gwb",
            "bt_sluice_v2",
        ],
        help="Target system configuration",
    )
    parser.add_argument("--cmd", required=True, help="RV64GC ELF binary path")
    parser.add_argument(
        "--options", default="", help="Command-line arguments for the binary"
    )
    parser.add_argument("--mesh-rows", type=int, default=8)
    parser.add_argument("--mesh-cols", type=int, default=8)
    parser.add_argument("--l2-bank-size", default="512kB")
    parser.add_argument("--cacheline-size", type=int, default=64)
    parser.add_argument("--mem-size", default="4GB")
    parser.add_argument("--cpu-clock", default="2GHz")
    parser.add_argument("--max-ticks", type=int, default=0)

    # 2027 Extensions: Pipelined Tiny Core, Multi-Chiplet UCIe, Virtualized vDTS
    parser.add_argument(
        "--tiny-cpu",
        choices=["timing", "minor"],
        default="timing",
        help="Tiny core microarchitecture ('minor' = 4-stage pipelined, 'timing' = legacy blocking)",
    )
    parser.add_argument(
        "--tiny-l1d-size",
        default="4kB",
        help="Tiny core L1I/L1D cache size (e.g., 4kB, 16kB, 32kB)",
    )
    parser.add_argument(
        "--tiny-l1d-assoc",
        type=int,
        default=0,
        help="Tiny core L1 associativity (0 = auto: 2 for 4kB, 4 for >=16kB)",
    )
    parser.add_argument("--chiplet-rows", type=int, default=1)
    parser.add_argument("--chiplet-cols", type=int, default=1)
    parser.add_argument("--ucie-latency", type=int, default=0)
    parser.add_argument("--vuli-lookup-latency", type=int, default=0)
    parser.add_argument("--shared-noc-extra-cycles", type=int, default=0)
    parser.add_argument("--preempt-interval", type=int, default=0)
    parser.add_argument("--preempt-duration", type=int, default=5000)

    # 2030+ Sluice v2 & Vera-Rubin/Feynman Packaging Extensions
    parser.add_argument(
        "--enable-clean-retain",
        action="store_true",
        default=False,
        help="Sluice v2: retain flushed G_M lines in Clean (C) state instead of evicting to I",
    )
    parser.add_argument(
        "--enable-norfo",
        action="store_true",
        default=False,
        help="Sluice v2: No-RFO partial-valid store allocation (G_MP) using WriteMask",
    )
    parser.add_argument(
        "--l2-numa-chiplets",
        action="store_true",
        default=False,
        help="Enable 2-tier NUMA L2/HBM bank coloring (shared interleaved + per-chiplet local pools)",
    )
    parser.add_argument(
        "--mem-tier",
        choices=["hbm4e", "c2c_hbm4e", "lpddr5x", "ddr4"],
        default="ddr4",
        help="Main memory tier timing/BW model (hbm4e, c2c_hbm4e, lpddr5x, ddr4)",
    )
    parser.add_argument(
        "--pkg-tier",
        choices=["custom", "mono", "cowosl_8c", "ucie_20c", "c2c_40c"],
        default="custom",
        help="2030+ packaging interconnect preset (overrides --ucie-latency when not custom)",
    )
    parser.add_argument(
        "--real-dram-ctrl",
        action="store_true",
        default=False,
        help="Use cycle-accurate gem5 MemCtrl (HBM_2000_4H_1x64 / LPDDR5_6400) instead of SimpleMemory",
    )
    parser.add_argument(
        "--vuitt-entries",
        type=int,
        default=0,
        help="Per-core LRU vUITT$ capacity (0 = fixed-latency mode; e.g., 16 or 64)",
    )
    parser.add_argument(
        "--vuitt-miss-latency",
        type=int,
        default=32,
        help="L2-backed vUITT$ miss refill latency in cycles (used when --vuitt-entries > 0)",
    )

    args = parser.parse_args()
    if args.tiny_l1d_assoc <= 0:
        args.tiny_l1d_assoc = 2 if args.tiny_l1d_size in ("4kB", "4KiB") else 4
    if args.config == "bt_sluice_v2":
        args.enable_clean_retain = True
        args.enable_norfo = True
    pkg_lat_map = {"mono": 0, "cowosl_8c": 8, "ucie_20c": 20, "c2c_40c": 40}
    if args.pkg_tier != "custom":
        args.ucie_latency = pkg_lat_map[args.pkg_tier]

    (
        num_big,
        num_tiny,
        core_router_ids,
        is_big_list,
        l2_router_ids,
    ) = compute_placement(
        args.config,
        args.mesh_rows,
        args.mesh_cols,
        args.chiplet_rows,
        args.chiplet_cols,
    )

    system = System()
    system.clk_domain = SrcClockDomain(
        clock=args.cpu_clock, voltage_domain=VoltageDomain()
    )
    system.mem_mode = "timing"
    num_chiplets = args.chiplet_rows * args.chiplet_cols
    if args.l2_numa_chiplets and num_chiplets > 1:
        # Pool 0: 2GB globally 64B-interleaved (shared RO serving tables, code, brk)
        # Pools 1..C: 512MB per chiplet (first-touch local stacks, PrivateWorkerSlot, arenas)
        chip_bytes = (2 * 1024 * 1024 * 1024) // num_chiplets
        base_local = 2 * 1024 * 1024 * 1024
        ranges = [AddrRange(0, size=base_local)]
        for c in range(num_chiplets):
            ranges.append(AddrRange(base_local + c * chip_bytes, size=chip_bytes))
        system.mem_ranges = ranges
    else:
        system.mem_ranges = [AddrRange(args.mem_size)]
    system.cache_line_size = args.cacheline_size
    system.multi_thread = False

    cpus = []
    for i, is_big in enumerate(is_big_list):
        if is_big:
            cpus.append(make_big_o3_cpu(i, system.clk_domain))
        else:
            cpus.append(make_tiny_io_cpu(i, system.clk_domain, args.tiny_cpu))
    system.cpu = cpus

    # Select coherence protocol
    is_chi = args.config in ("bt_chi", "bt_chi_vdts", "o3x8_chi")
    if is_chi:
        build_chi_ruby(
            system, cpus, is_big_list, core_router_ids, l2_router_ids, args
        )
    else:
        tiny_mode_map = {
            "serial_io": 0,
            "o3x1": 0,
            "o3x4": 0,
            "o3x8": 0,
            "bt_mesi": 0,
            "bt_mesi_vdts": 0,
            "bt_hcc_dnv": 1,
            "bt_hcc_dts_dnv": 1,
            "bt_hcc_gwt": 2,
            "bt_hcc_dts_gwt": 2,
            "bt_hcc_gwb": 3,
            "bt_hcc_dts_gwb": 3,
            "bt_hcc_edts_gwb": 3,
            "bt_sluice_v2": 3,
        }
        build_hcc_ruby(
            system,
            cpus,
            is_big_list,
            core_router_ids,
            l2_router_ids,
            tiny_mode_map[args.config],
            args,
        )

    # Attach ULI / vDTS mesh hardware
    big_core_ids = [i for i, b in enumerate(is_big_list) if b]
    system.uli_network = UliNetwork(
        clk_domain=system.clk_domain,
        num_rows=args.mesh_rows,
        num_cols=args.mesh_cols,
        channel_latency=1,
        router_latency=1,
        cpus=cpus,
        big_core_ids=big_core_ids,
        router_ids=core_router_ids,
        chiplet_rows=args.chiplet_rows,
        chiplet_cols=args.chiplet_cols,
        ucie_latency=args.ucie_latency,
        vuli_lookup_latency=args.vuli_lookup_latency,
        shared_noc_extra_cycles=args.shared_noc_extra_cycles,
        preempt_interval_cycles=args.preempt_interval,
        preempt_duration_cycles=args.preempt_duration,
        vuitt_entries=args.vuitt_entries,
        vuitt_miss_latency=args.vuitt_miss_latency,
    )

    # Configure SE-mode RISC-V Linux workload
    system.workload = SEWorkload.init_compatible(args.cmd)
    process = Process()
    process.executable = args.cmd
    process.cmd = [args.cmd] + (shlex.split(args.options) if args.options else [])
    for cpu in cpus:
        cpu.workload = process
        cpu.createThreads()

    root = Root(full_system=False, system=system)
    m5.instantiate()

    chip_desc = (
        f"{args.chiplet_rows}x{args.chiplet_cols} chiplets (UCIe={args.ucie_latency}c)"
        if args.chiplet_rows * args.chiplet_cols > 1
        else "monolithic"
    )
    print(
        f"[big.TINY] Starting {args.config}: {num_big} big + {num_tiny} tiny ({args.tiny_cpu}) "
        f"({args.mesh_rows}x{args.mesh_cols} {chip_desc}, "
        f"{'CHI' if is_chi else 'HCC_Two_Level'}, vUITT={args.vuli_lookup_latency}c)"
    )
    if args.max_ticks > 0:
        exit_event = m5.simulate(args.max_ticks)
    else:
        exit_event = m5.simulate()

    print(
        f"[big.TINY] Exiting @ tick {m5.curTick()} because {exit_event.getCause()}"
    )


if __name__ in ("__main__", "__m5_main__"):
    main()
