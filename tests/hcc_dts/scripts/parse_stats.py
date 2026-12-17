#!/usr/bin/env python3
"""
Parse gem5 ROI stats.txt files for big.TINY HCC / DTS / MESI / CHI evaluations.

Extracts:
  - ROI execution ticks, cycles, total dynamic instructions
  - L1D cache hit rate (all cores, big cores, tiny cores)
  - HCC whole-L1D invalidation & flush counts (ops, lines, cycles)
  - Aggregated Tiny Core execution time breakdown (Figure 7)
  - On-chip network traffic breakdown in bytes across 9 categories (Figure 8)
    plus Garnet 3.0 flit/packet/hop/latency metrics
  - ULI network utilization, hops, round-trip latency, interrupt latency, handler %
"""

import json
import os
import re
import sys
from collections import defaultdict


def load_roi_stats(stats_path):
    """
    Parse the first non-empty Begin/End Simulation Statistics block (the ROI
    dump emitted by m5_dump_stats right after m5_reset_stats).
    Falls back to the last block if only one block exists.
    """
    blocks = []
    cur = {}
    in_block = False
    with open(stats_path, "r") as f:
        for line in f:
            s = line.strip()
            if s.startswith("---------- Begin Simulation Statistics"):
                cur = {}
                in_block = True
                continue
            if s.startswith("---------- End Simulation Statistics"):
                if cur:
                    blocks.append(cur)
                in_block = False
                continue
            if not in_block or not s or s.startswith("#"):
                continue
            if "|" in s:
                # Pipe-delimited vector stat (e.g. Garnet flits_injected per vnet)
                head_part, *vec_parts = s.split("|")
                vkey = head_part.strip()
                vals = []
                for vp in vec_parts:
                    toks = vp.strip().split()
                    if toks:
                        try:
                            vals.append(float(toks[0]))
                        except ValueError:
                            pass
                if vals:
                    cur[vkey + "__vec"] = vals
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            key, val_str = parts[0], parts[1]
            try:
                val = float(val_str)
            except ValueError:
                continue
            cur[key] = val

    if not blocks:
        return {}
    # Pick the first block with simTicks > 0 (ROI dump after m5_reset_stats)
    for b in blocks:
        if b.get("simTicks", 0.0) > 0:
            return b
    return blocks[0]


def extract_metrics(stats_path, num_big=4, mesh_rows=8, mesh_cols=8):
    st = load_roi_stats(stats_path)
    if not st:
        return None

    sim_ticks = st.get("simTicks", 0.0)
    # 2GHz clock => 500 ticks/cycle
    sim_cycles = sim_ticks / 500.0 if sim_ticks > 0 else 0.0
    sim_insts = st.get("simInsts", 0.0)

    # Detect whether this run is CHI or HCC_Two_Level
    is_chi = any(".l1d.cache." in k for k in st.keys())

    # L1D hits & misses
    l1d_hits_all = l1d_misses_all = 0.0
    l1d_hits_tiny = l1d_misses_tiny = 0.0
    inv_ops = inv_lines = flush_ops = flush_lines = flush_cycles = 0.0

    if not is_chi:
        l1_re = re.compile(r"^system\.ruby\.l1_cntrl(\d+)\.L1Dcache\.m_demand_(hits|misses)$")
        hcc_re = re.compile(r"^system\.ruby\.l1_cntrl(\d+)\.sequencer\.hcc\.(invOps|invLines|flushOps|flushLines|flushCycles)$")
        for k, v in st.items():
            m = l1_re.match(k)
            if m:
                cid = int(m.group(1))
                kind = m.group(2)
                if kind == "hits":
                    l1d_hits_all += v
                    if cid >= num_big:
                        l1d_hits_tiny += v
                else:
                    l1d_misses_all += v
                    if cid >= num_big:
                        l1d_misses_tiny += v
                continue
            m = hcc_re.match(k)
            if m:
                cid = int(m.group(1))
                field = m.group(2)
                if field == "invOps":
                    inv_ops += v
                elif field == "invLines":
                    inv_lines += v
                elif field == "flushOps":
                    flush_ops += v
                elif field == "flushLines":
                    flush_lines += v
                elif field == "flushCycles":
                    flush_cycles += v
    else:
        chi_l1_re = re.compile(r"^system\.cpu(\d+)\.l1d\.cache\.m_demand_(hits|misses)$")
        for k, v in st.items():
            m = chi_l1_re.match(k)
            if m:
                cid = int(m.group(1))
                kind = m.group(2)
                if kind == "hits":
                    l1d_hits_all += v
                    if cid >= num_big:
                        l1d_hits_tiny += v
                else:
                    l1d_misses_all += v
                    if cid >= num_big:
                        l1d_misses_tiny += v

    l1d_hit_rate = (
        l1d_hits_all / (l1d_hits_all + l1d_misses_all)
        if (l1d_hits_all + l1d_misses_all) > 0
        else 0.0
    )
    l1d_hit_rate_tiny = (
        l1d_hits_tiny / (l1d_hits_tiny + l1d_misses_tiny)
        if (l1d_hits_tiny + l1d_misses_tiny) > 0
        else l1d_hit_rate
    )

    # Tiny core execution time breakdown (Figure 7)
    exec_bd = defaultdict(float)
    bd_re = re.compile(
        r"^system\.cpu(\d+)\.execBreakdown\.(instFetchCycles|dataLoadCycles|dataStoreCycles|atomicCycles|flushCycles|otherCycles)$"
    )
    tiny_cpu_count = 0
    tiny_seen = set()
    for k, v in st.items():
        m = bd_re.match(k)
        if m:
            cid = int(m.group(1))
            tiny_seen.add(cid)
            exec_bd[m.group(2)] += v
    tiny_cpu_count = len(tiny_seen)

    # Garnet 3.0 network stats
    net = {
        "flits_injected": st.get("system.ruby.network.flits_injected::total", 0.0),
        "flits_received": st.get("system.ruby.network.flits_received::total", 0.0),
        "packets_injected": st.get("system.ruby.network.packets_injected::total", 0.0),
        "avg_flit_latency": st.get("system.ruby.network.average_flit_latency", 0.0),
        "avg_packet_latency": st.get("system.ruby.network.average_packet_latency", 0.0),
        "avg_hops": st.get("system.ruby.network.average_hops", 0.0),
    }
    # Total bytes transferred over Garnet 3.0 (16B per flit * avg_hops or injected flits * 16B)
    net["injected_bytes"] = net["flits_injected"] * 16.0

    # 9-category network traffic breakdown (Figure 8) from SLICC event counts
    traffic = defaultdict(float)
    if not is_chi:
        def s(name):
            return st.get(name + "::total", st.get(name, 0.0))

        l2_p = "system.ruby.L2Cache_Controller."
        l1_p = "system.ruby.L1Cache_Controller."
        dir_p = "system.ruby.Directory_Controller."

        traffic["cpu_req"] = 8.0 * (
            s(l2_p + "L1_GETS")
            + s(l2_p + "L1_GET_INSTR")
            + s(l2_p + "L1_GETX")
            + s(l2_p + "L1_UPGRADE")
            + s(l2_p + "DNV_GETS")
            + s(l2_p + "DNV_GETX")
            + s(l2_p + "HCC_READ")
        )
        traffic["data_resp"] = 72.0 * (
            s(l1_p + "Data")
            + s(l1_p + "Data_Exclusive")
            + s(l1_p + "Data_all_Acks")
            + s(l1_p + "LLSC_Data_all_Acks")
            + s(l1_p + "HCC_Data")
        )
        traffic["wb_req"] = 72.0 * (
            s(l2_p + "L1_PUTX")
            + s(l2_p + "L1_PUTX_old")
            + s(l2_p + "DNV_PUTX")
            + s(l2_p + "DNV_PUTX_old")
            + s(l2_p + "HCC_WB")
            + s(l2_p + "HCC_WT")
        )
        traffic["sync_req"] = (
            8.0 * (s(l2_p + "HCC_AMO") + s(l2_p + "HCC_LL") + s(l2_p + "HCC_SC_Hit") + s(l2_p + "HCC_SC_Miss"))
            + st.get("system.uli_network.reqBytes", 0.0)
        )
        traffic["sync_resp"] = (
            72.0 * (s(l1_p + "HCC_AMO_Ack") + s(l1_p + "HCC_LL_Data"))
            + 8.0 * (s(l1_p + "HCC_SC_Success") + s(l1_p + "HCC_SC_Fail"))
            + st.get("system.uli_network.respBytes", 0.0)
        )
        traffic["dram_req"] = (
            8.0 * s(dir_p + "Fetch")
            + 72.0 * s(dir_p + "Data")
            + 8.0 * s(dir_p + "CleanReplacement")
        )
        traffic["dram_resp"] = (
            72.0 * s(l2_p + "Mem_Data")
            + 8.0 * s(l2_p + "Mem_Ack")
        )
        traffic["coh_req"] = 8.0 * (
            s(l1_p + "Inv")
            + s(l1_p + "Fwd_GETS")
            + s(l1_p + "Fwd_GETX")
            + s(l1_p + "Fwd_GET_INSTR")
        )
        traffic["coh_resp"] = (
            8.0 * (
                s(l1_p + "Ack")
                + s(l1_p + "Ack_all")
                + s(l1_p + "LLSC_Ack_all")
                + s(l1_p + "WB_Ack")
                + s(l2_p + "Ack")
                + s(l2_p + "Ack_all")
                + s(l2_p + "Unblock")
                + s(l2_p + "Exclusive_Unblock")
            )
            + 72.0 * (
                s(l2_p + "WB_Data")
                + s(l2_p + "WB_Data_clean")
                + s(l1_p + "DataS_fromL1")
            )
        )
    else:
        # CHI: report Garnet injected bytes by virtual network (0=req, 1=snp, 2=rsp, 3=dat)
        fvec = st.get("system.ruby.network.flits_injected__vec", [0.0, 0.0, 0.0, 0.0])
        while len(fvec) < 4:
            fvec.append(0.0)
        traffic["chi_req_bytes"] = fvec[0] * 16.0
        traffic["chi_snp_bytes"] = fvec[1] * 16.0
        traffic["chi_rsp_bytes"] = fvec[2] * 16.0
        traffic["chi_dat_bytes"] = fvec[3] * 16.0
        traffic["chi_alloc_snoop"] = st.get("system.ruby.Cache_Controller.AllocSnoop::total", 0.0)
        traffic["chi_comp_ack"] = st.get("system.ruby.Cache_Controller.CompAck::total", 0.0)
        traffic["chi_read_shared"] = st.get("system.ruby.Cache_Controller.ReadShared::total", 0.0)
        traffic["chi_read_unique"] = st.get("system.ruby.Cache_Controller.ReadUnique::total", 0.0)
        traffic["chi_clean_unique"] = st.get("system.ruby.Cache_Controller.CleanUnique::total", 0.0)

    # ULI network stats
    uli_reqs = st.get("system.uli_network.reqsSent", 0.0)
    uli_acks = st.get("system.uli_network.respsAck", 0.0)
    uli_nacks = st.get("system.uli_network.respsNack", 0.0)
    uli_msgs = uli_reqs + uli_acks + uli_nacks
    uli_hops = st.get("system.uli_network.totalHops", 0.0)
    uli_net_lat = st.get("system.uli_network.totalNetLatencyCycles", 0.0)
    uli_rt_lat = st.get("system.uli_network.totalRoundTripCycles", 0.0)
    uli_rt_cnt = st.get("system.uli_network.roundTripsCompleted", 0.0)
    uli_link_busy = st.get("system.uli_network.linkBusyCycles", 0.0)
    uli_tiny_cnt = st.get("system.uli_network.tinyInterruptCount", 0.0)
    uli_tiny_lat = st.get("system.uli_network.tinyInterruptLatencyCycles", 0.0)
    uli_big_cnt = st.get("system.uli_network.bigInterruptCount", 0.0)
    uli_big_lat = st.get("system.uli_network.bigInterruptLatencyCycles", 0.0)
    uli_handler_cyc = st.get("system.uli_network.totalHandlerCycles", 0.0)

    # R x C mesh has 2 * (R*(C-1) + (R-1)*C) directed links across 2 VCs
    num_dir_links = max(1, 2 * (mesh_rows * (mesh_cols - 1) + (mesh_rows - 1) * mesh_cols))
    total_link_cycles = sim_cycles * float(num_dir_links) if sim_cycles > 0 else 1.0
    total_core_cycles = sim_cycles * max(1, tiny_cpu_count + num_big) if sim_cycles > 0 else 1.0

    uli = {
        "reqs_sent": uli_reqs,
        "resps_ack": uli_acks,
        "resps_nack": uli_nacks,
        "avg_oneway_hops": uli_hops / uli_msgs if uli_msgs > 0 else 0.0,
        "avg_oneway_lat": uli_net_lat / uli_msgs if uli_msgs > 0 else 0.0,
        "avg_rt_lat": uli_rt_lat / uli_rt_cnt if uli_rt_cnt > 0 else 0.0,
        "net_util_pct": 100.0 * uli_link_busy / total_link_cycles,
        "tiny_int_cnt": uli_tiny_cnt,
        "tiny_int_avg_lat": uli_tiny_lat / uli_tiny_cnt if uli_tiny_cnt > 0 else 0.0,
        "big_int_cnt": uli_big_cnt,
        "big_int_avg_lat": uli_big_lat / uli_big_cnt if uli_big_cnt > 0 else 0.0,
        "handler_cycles": uli_handler_cyc,
        "handler_overhead_pct": 100.0 * uli_handler_cyc / total_core_cycles,
    }

    return {
        "sim_ticks": sim_ticks,
        "sim_cycles": sim_cycles,
        "sim_insts": sim_insts,
        "is_chi": is_chi,
        "l1d_hits": l1d_hits_all,
        "l1d_misses": l1d_misses_all,
        "l1d_hit_rate": l1d_hit_rate,
        "l1d_hit_rate_tiny": l1d_hit_rate_tiny,
        "inv_ops": inv_ops,
        "inv_lines": inv_lines,
        "flush_ops": flush_ops,
        "flush_lines": flush_lines,
        "flush_cycles": flush_cycles,
        "exec_breakdown": dict(exec_bd),
        "network": net,
        "traffic": dict(traffic),
        "traffic_total_bytes": sum(traffic.values()),
        "uli": uli,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: parse_stats.py <stats.txt>")
        sys.exit(1)
    res = extract_metrics(sys.argv[1])
    print(json.dumps(res, indent=2))
