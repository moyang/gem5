#!/usr/bin/env python3
"""
big.TINY Manycore System Simulation Configuration for gem5 v26

Implements the hardware architectures evaluated in:
  Moyang Wang, Tuan Ta, Lin Cheng, and Christopher Batten,
  "Efficiently Supporting Dynamic Task Parallelism on Heterogeneous
   Cache-Coherent Systems", ISCA 2020.

Additionally supports direct comparison against gem5's production-grade
Arm AMBA 5 CHI coherence protocol (`bt_chi`, `o3x8_chi`) on the exact same
big.TINY 8x8 / 8x32 Garnet 3.0 mesh topology.

Supported --config modes:
  serial_io       : 1 Tiny in-order core (4KB L1I/L1D, MESI)
  o3x1            : 1 Big O3 core (64KB L1I/L1D, MESI)
  o3x4            : 4 Big O3 cores (64KB L1I/L1D, MESI)
  o3x8            : 8 Big O3 cores (64KB L1I/L1D, MESI)
  o3x8_chi        : 8 Big O3 cores (64KB L1I/L1D, Arm AMBA 5 CHI)
  bt_mesi         : 4 Big + N Tiny cores, full-system MESI
  bt_chi          : 4 Big + N Tiny cores, full-system Arm AMBA 5 CHI
  bt_hcc_dnv      : 4 Big (MESI) + N Tiny (DeNovoSync)
  bt_hcc_gwt      : 4 Big (MESI) + N Tiny (GPU-WT)
  bt_hcc_gwb      : 4 Big (MESI) + N Tiny (GPU-WB)
  bt_hcc_dts_dnv  : 4 Big (MESI) + N Tiny (DeNovoSync) + ULI/DTS
  bt_hcc_dts_gwt  : 4 Big (MESI) + N Tiny (GPU-WT) + ULI/DTS
  bt_hcc_dts_gwb  : 4 Big (MESI) + N Tiny (GPU-WB) + ULI/DTS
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
    """Table II Big Core: 4-way O3, 16-entry LQ/SQ, 128 PhysReg, 128 ROB."""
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


def make_tiny_io_cpu(cpu_id, clk_domain):
    """Table II Tiny Core: single-issue, in-order, 1-cycle non-memory execute."""
    cpu = RiscvTimingSimpleCPU(
        cpu_id=cpu_id,
        clk_domain=clk_domain,
    )
    cpu.createInterruptController()
    return cpu


def compute_placement(config, num_rows, num_cols):
    """
    Returns (num_big, num_tiny, core_router_ids, is_big_list) matching
    Figure 1 of the ISCA 2020 paper: big cores sit on the bottom row
    (row = num_rows - 1) adjacent to L2 banks and DRAM controllers.
    Core 0 is always a Big core (except serial_io) so main() runs on Big Core 0.
    """
    bottom_row = num_rows - 1
    if config == "serial_io":
        return 0, 1, [bottom_row * num_cols + 0], [False]
    if config == "o3x1":
        return 1, 0, [bottom_row * num_cols + 0], [True]
    if config == "o3x4":
        step = max(1, num_cols // 4)
        routers = [bottom_row * num_cols + i * step for i in range(4)]
        return 4, 0, routers, [True] * 4
    if config in ("o3x8", "o3x8_chi"):
        routers = [bottom_row * num_cols + i for i in range(min(8, num_cols))]
        return len(routers), 0, routers, [True] * len(routers)

    # big.TINY: 4 big cores on bottom row evenly spaced, rest are tiny cores
    num_big = 4
    total_cores = num_rows * num_cols
    num_tiny = total_cores - num_big
    step = num_cols // num_big
    big_routers = [bottom_row * num_cols + i * step for i in range(num_big)]
    big_set = set(big_routers)
    tiny_routers = [r for r in range(total_cores) if r not in big_set]
    core_router_ids = big_routers + tiny_routers
    is_big_list = [True] * num_big + [False] * num_tiny
    return num_big, num_tiny, core_router_ids, is_big_list


def build_garnet_mesh_links(
    network, num_rows, num_cols, link_latency, router_latency, ext_bindings
):
    """
    Build an R x C Garnet 3.0 2D mesh with strict XY routing (East/West link
    weight = 1, North/South link weight = 2) and attach external controllers
    according to ext_bindings = [(controller, router_id), ...].
    """
    num_routers = num_rows * num_cols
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
                int_links.append(
                    GarnetIntLink(
                        link_id=link_count,
                        src_node=routers[east_out],
                        dst_node=routers[west_in],
                        src_outport="East",
                        dst_inport="West",
                        latency=link_latency,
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
                        latency=link_latency,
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
                int_links.append(
                    GarnetIntLink(
                        link_id=link_count,
                        src_node=routers[north_out],
                        dst_node=routers[south_in],
                        src_outport="North",
                        dst_inport="South",
                        latency=link_latency,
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
                        latency=link_latency,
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


def build_hcc_ruby(
    system, cpus, is_big_list, core_router_ids, tiny_mode, args
):
    """Build HCC_Two_Level Ruby memory system on Garnet 3.0 mesh."""
    num_rows = args.mesh_rows
    num_cols = args.mesh_cols
    num_l2 = num_cols
    num_dirs = num_cols
    l2_bits = int(math.log2(num_l2))
    block_size_bits = int(math.log2(args.cacheline_size))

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
        l1_size = "64kB" if is_big else "4kB"

        l1i_cache = RubyCache(
            size=l1_size,
            assoc=2,
            start_index_bit=block_size_bits,
            is_icache=True,
            dataAccessLatency=1,
            tagAccessLatency=1,
        )
        l1d_cache = RubyCache(
            size=l1_size,
            assoc=2,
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
            l1_request_latency=1,
            l1_response_latency=1,
            to_l2_latency=1,
            send_evictions=is_big,
            prefetcher=prefetcher,
            ruby_system=ruby_system,
            clk_domain=cpu.clk_domain,
            transitions_per_cycle=16,
            number_of_TBEs=128,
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

    # Shared banked L2 cache (512KB per bank, 8-way, 1 per mesh column on bottom row)
    bottom_row = num_rows - 1
    l2_index_start = block_size_bits + l2_bits
    for i in range(num_l2):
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
            number_of_TBEs=256,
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
        ext_bindings.append((l2_cntrl, bottom_row * num_cols + i))

    # Banked Directory + Main Memory Controllers (1 per column on bottom row)
    # 2 GB/s per controller -> 16 GB/s for 8 columns (Table II), 64 GB/s for 32 cols (Table V)
    dir_bits = int(math.log2(num_dirs))
    mem_range = system.mem_ranges[0]
    mem_cntrls = []
    for i in range(num_dirs):
        addr_range = AddrRange(
            mem_range.start,
            size=mem_range.size(),
            intlvHighBit=block_size_bits + dir_bits - 1,
            intlvBits=dir_bits,
            intlvMatch=i,
        )
        dir_cntrl = HCC_Two_Level_Directory_Controller(
            version=i,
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
        setattr(ruby_system, f"dir_cntrl{i}", dir_cntrl)

        mem_ctrl = SimpleMemory(
            range=addr_range,
            latency="40ns",
            bandwidth="2GB/s",
        )
        dir_cntrl.memory_out_port = mem_ctrl.port
        mem_cntrls.append(mem_ctrl)

        dir_cntrls.append(dir_cntrl)
        ext_bindings.append((dir_cntrl, bottom_row * num_cols + i))

    system.mem_ctrls = mem_cntrls

    build_garnet_mesh_links(
        network=network,
        num_rows=num_rows,
        num_cols=num_cols,
        link_latency=1,
        router_latency=1,
        ext_bindings=ext_bindings,
    )

    ruby_system.num_of_sequencers = len(cpus)
    ruby_system.sys_port_proxy = RubyPortProxy(ruby_system=ruby_system)
    system.system_port = ruby_system.sys_port_proxy.in_ports


def build_chi_ruby(system, cpus, is_big_list, core_router_ids, args):
    """
    Build gem5's production Arm AMBA 5 CHI coherence protocol on the exact
    same big.TINY 8x8 / 8x32 Garnet 3.0 mesh topology (private L1I/L1D RN-Fs,
    shared banked 512KB HN-F L2 with directory/snoop filter, banked SN-F DRAM).
    """
    from ruby import CHI_config

    num_rows = args.mesh_rows
    num_cols = args.mesh_cols
    num_hnf = num_cols
    num_snf = num_cols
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

    # Configure CHI data channel size to 64B (1 CHI DAT message per cache line;
    # Garnet 3.0 ni_flit_size=16 still packetizes each 72B message into 5 flits)
    CHI_config.NoC_Params.network = "garnet"
    CHI_config.NoC_Params.data_width = 64
    CHI_config.NoC_Params.cntrl_msg_size = 8

    ext_bindings = []
    rnfs = []
    all_sequencers = []

    for i, (cpu, is_big, router_id) in enumerate(
        zip(cpus, is_big_list, core_router_ids)
    ):
        l1_size = "64kB" if is_big else "4kB"

        class CustomL1I(RubyCache):
            size = l1_size
            assoc = 2
            dataAccessLatency = 1
            tagAccessLatency = 1

        class CustomL1D(RubyCache):
            size = l1_size
            assoc = 2
            dataAccessLatency = 1
            tagAccessLatency = 1

        rnf = CHI_config.CHI_RNF(
            [cpu],
            ruby_system,
            CustomL1I,
            CustomL1D,
            args.cacheline_size,
        )
        # Set 1-cycle L1 response/request latencies and generous TBEs for 64 cores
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

    # Shared banked HN-F L2 cache (512KB per bank, 8-way, bottom row)
    bottom_row = num_rows - 1
    hnf_list = list(range(num_hnf))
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
    for i in range(num_hnf):
        hnf = CHI_config.CHI_HNF(i, ruby_system, CustomHNFCache, None)
        c = hnf.getAllControllers()[0]
        c.data_channel_size = 64
        c.number_of_TBEs = 128
        c.number_of_repl_TBEs = 64
        c.transitions_per_cycle = 32
        setattr(ruby_system, f"hnf_{i}", hnf)
        hnfs.append(hnf)
        hnf_cntrls.append(c)
        ext_bindings.append((c, bottom_row * num_cols + i))

    # Banked SN-F DRAM controllers (2GB/s per channel, bottom row)
    snf_bits = int(math.log2(num_snf))
    mem_range = system.mem_ranges[0]
    mem_cntrls = []
    snf_cntrls = []
    for i in range(num_snf):
        addr_range = AddrRange(
            mem_range.start,
            size=mem_range.size(),
            intlvHighBit=block_size_bits + snf_bits - 1,
            intlvBits=snf_bits,
            intlvMatch=i,
        )
        mem_ctrl = SimpleMemory(
            range=addr_range,
            latency="40ns",
            bandwidth="2GB/s",
        )
        mem_cntrls.append(mem_ctrl)
        snf = CHI_config.CHI_SNF_MainMem(ruby_system, None, mem_ctrl)
        c = snf.getAllControllers()[0]
        c.data_channel_size = 64
        c.transitions_per_cycle = 32
        setattr(ruby_system, f"snf_{i}", snf)
        snf_cntrls.append(c)
        ext_bindings.append((c, bottom_row * num_cols + i))

    system.mem_ctrls = mem_cntrls

    # Connect downstream destinations: RN-F -> HN-F -> SN-F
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
    )

    ruby_system.num_of_sequencers = len(all_sequencers)
    ruby_system.sys_port_proxy = RubyPortProxy(ruby_system=ruby_system)
    system.system_port = ruby_system.sys_port_proxy.in_ports


def main():
    parser = argparse.ArgumentParser(
        description="big.TINY HCC/DTS/MESI/CHI Simulation Runner"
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
            "bt_chi",
            "bt_hcc_dnv",
            "bt_hcc_gwt",
            "bt_hcc_gwb",
            "bt_hcc_dts_dnv",
            "bt_hcc_dts_gwt",
            "bt_hcc_dts_gwb",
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
    args = parser.parse_args()

    num_big, num_tiny, core_router_ids, is_big_list = compute_placement(
        args.config, args.mesh_rows, args.mesh_cols
    )
    total_cpus = num_big + num_tiny

    system = System()
    system.clk_domain = SrcClockDomain(
        clock=args.cpu_clock, voltage_domain=VoltageDomain()
    )
    system.mem_mode = "timing"
    system.mem_ranges = [AddrRange(args.mem_size)]
    system.cache_line_size = args.cacheline_size
    system.multi_thread = False

    cpus = []
    for i, is_big in enumerate(is_big_list):
        if is_big:
            cpus.append(make_big_o3_cpu(i, system.clk_domain))
        else:
            cpus.append(make_tiny_io_cpu(i, system.clk_domain))
    system.cpu = cpus

    # Select coherence protocol
    is_chi = args.config in ("bt_chi", "o3x8_chi")
    if is_chi:
        build_chi_ruby(system, cpus, is_big_list, core_router_ids, args)
    else:
        tiny_mode_map = {
            "serial_io": 0,
            "o3x1": 0,
            "o3x4": 0,
            "o3x8": 0,
            "bt_mesi": 0,
            "bt_hcc_dnv": 1,
            "bt_hcc_dts_dnv": 1,
            "bt_hcc_gwt": 2,
            "bt_hcc_dts_gwt": 2,
            "bt_hcc_gwb": 3,
            "bt_hcc_dts_gwb": 3,
        }
        build_hcc_ruby(
            system,
            cpus,
            is_big_list,
            core_router_ids,
            tiny_mode_map[args.config],
            args,
        )

    # Attach ULI mesh hardware for DTS configs (and always instantiate so
    # CSR_ULI_CORE_ID works cleanly across all runs)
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

    print(
        f"[big.TINY] Starting {args.config}: {num_big} big + {num_tiny} tiny "
        f"({args.mesh_rows}x{args.mesh_cols} mesh, "
        f"{'CHI' if is_chi else 'HCC_Two_Level'})"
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
