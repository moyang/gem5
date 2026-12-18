# Copyright (c) 2026 HCC-vDTS gem5 Infrastructure
# All rights reserved.

from m5.objects.ClockedObject import ClockedObject
from m5.params import *
from m5.proxy import *


class UliNetwork(ClockedObject):
    type = "UliNetwork"
    cxx_header = "dev/riscv/uli_network.hh"
    cxx_class = "gem5::RiscvISA::UliNetwork"

    num_rows = Param.Int(8, "Number of mesh rows")
    num_cols = Param.Int(8, "Number of mesh columns")
    channel_latency = Param.Cycles(1, "Per-hop channel latency in cycles")
    router_latency = Param.Cycles(1, "Per-hop router latency in cycles")
    cpus = VectorParam.BaseCPU([], "CPUs attached to the ULI mesh network")
    big_core_ids = VectorParam.Int(
        [], "Core IDs of big O3 cores for latency breakdown stats"
    )
    router_ids = VectorParam.Int(
        [], "Physical mesh router ID for each CPU (defaults to 0..N-1)"
    )

    # 2027 Multi-Chiplet UCIe Die-to-Die Bridge Parameters
    chiplet_rows = Param.Int(1, "Number of chiplets along mesh rows")
    chiplet_cols = Param.Int(1, "Number of chiplets along mesh columns")
    ucie_latency = Param.Cycles(
        0, "Additional UCIe die-to-die link crossing latency in cycles"
    )

    # 2027 Virtualized ULI (vUITT / AIA / UINTR-class) Parameters
    vuli_lookup_latency = Param.Cycles(
        0, "Hardware vUITT / UPID virtualization lookup and delivery latency"
    )
    shared_noc_extra_cycles = Param.Cycles(
        0, "Extra per-hop contention delay when sharing a VC on the main NoC"
    )
    preempt_interval_cycles = Param.Cycles(
        0, "Periodic OS preemption interval (0 = disabled)"
    )
    preempt_duration_cycles = Param.Cycles(
        5000, "Duration a preempted worker's vUITT entry remains invalid"
    )
    vuitt_entries = Param.Int(
        0, "Per-core LRU vUITT$ capacity (0 = fixed-latency mode; >0 = real LRU cache)"
    )
    vuitt_miss_latency = Param.Cycles(
        32, "L2-backed vUITT$ miss refill latency in cycles"
    )
