# Copyright (c) 2026 Cornell University / HCC-DTS gem5 Reproduction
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
