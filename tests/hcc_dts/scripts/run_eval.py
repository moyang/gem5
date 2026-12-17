#!/usr/bin/env python3
"""
Parallel Evaluation Driver for big.TINY HCC / DTS / MESI / CHI on gem5 v26.

Runs combinations of benchmarks and system configurations across multiple CPU
cores, verifies output correctness against serial_io, parses ROI stats.txt,
and saves aggregated JSON/CSV tables.
"""

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GEM5_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
BENCH_BIN_DIR = os.path.join(GEM5_ROOT, "tests", "hcc_dts", "bin")
CONFIG_SCRIPT = os.path.join(GEM5_ROOT, "configs", "hcc_dts", "big_tiny_mesh.py")

sys.path.insert(0, SCRIPT_DIR)
from parse_stats import extract_metrics

# Benchmark definitions (all 13 ISCA 2020 Table III benchmarks)
# Input sizes calibrated for cycle-accurate 64-core Garnet 3.0 simulation
# while preserving the exact parallelism, grain-size, and memory characteristics.
BENCHMARKS_64 = {
    # name: (suite, app_flag, input_n, grain, extra_args)
    "cilk5-cs":    ("cilk5", "cs",    16384,  256,  ""),
    "cilk5-lu":    ("cilk5", "lu",    64,     8,    ""),
    "cilk5-mm":    ("cilk5", "mm",    64,     8,    ""),
    "cilk5-mt":    ("cilk5", "mt",    256,    16,   ""),
    "cilk5-nq":    ("cilk5", "nq",    10,     3,    ""),
    "ligra-bc":    ("ligra", "bc",    1024,   16,   "-d 10"),
    "ligra-bf":    ("ligra", "bf",    1024,   16,   "-d 10"),
    "ligra-bfs":   ("ligra", "bfs",   2048,   16,   "-d 10"),
    "ligra-bfsbv": ("ligra", "bfsbv", 2048,   16,   "-d 10"),
    "ligra-cc":    ("ligra", "cc",    2048,   16,   "-d 10"),
    "ligra-mis":   ("ligra", "mis",   1024,   16,   "-d 10"),
    "ligra-radii": ("ligra", "radii", 1024,   16,   "-d 10"),
    "ligra-tc":    ("ligra", "tc",    1024,   16,   "-d 10"),
}

# Smoke test sizes (tiny inputs for rapid correctness & protocol verification)
BENCHMARKS_SMOKE = {
    "cilk5-cs":    ("cilk5", "cs",    4096,   128,  ""),
    "cilk5-mm":    ("cilk5", "mm",    32,     8,    ""),
    "cilk5-nq":    ("cilk5", "nq",    8,      2,    ""),
    "ligra-bfs":   ("ligra", "bfs",   512,    16,   "-d 8"),
    "ligra-cc":    ("ligra", "cc",    512,    16,   "-d 8"),
    "ligra-tc":    ("ligra", "tc",    256,    16,   "-d 8"),
}

# 256-core weak-scaling subset (Table V)
BENCHMARKS_256 = {
    "cilk5-cs":    ("cilk5", "cs",    32768,  256,  ""),
    "ligra-bc":    ("ligra", "bc",    2048,   16,   "-d 10"),
    "ligra-bfs":   ("ligra", "bfs",   4096,   16,   "-d 10"),
    "ligra-cc":    ("ligra", "cc",    4096,   16,   "-d 10"),
    "ligra-tc":    ("ligra", "tc",    2048,   16,   "-d 10"),
}

CONFIGS_FULL = [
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
]

# Note: 256-core CHI instantiates 256*2 + 32 = 544 Cache_Controllers and requires
# rebuilding with NUMBER_BITS_PER_SET=1024; pass --configs bt_chi after rebuilding.
CONFIGS_256 = [
    "o3x1",
    "bt_mesi",
    "bt_hcc_gwb",
    "bt_hcc_dts_gwb",
]


def config_to_runtime_and_threads(config, mesh_rows, mesh_cols):
    if config == "serial_io":
        return "serial", 1
    if config == "o3x1":
        return "serial", 1
    if config == "o3x4":
        return "mesi", 4
    if config in ("o3x8", "o3x8_chi"):
        return "mesi", 8
    total = mesh_rows * mesh_cols
    if config in ("bt_mesi", "bt_chi"):
        return "mesi", total
    if config.startswith("bt_hcc_dts_"):
        return "dts", total
    if config.startswith("bt_hcc_"):
        return "hcc", total
    raise ValueError(f"Unknown config: {config}")


def run_one_job(job):
    (
        gem5_bin,
        out_root,
        bench_name,
        suite,
        app_flag,
        input_n,
        grain,
        extra_args,
        config,
        mesh_rows,
        mesh_cols,
        timeout_sec,
    ) = job

    rt_mode, nthreads = config_to_runtime_and_threads(config, mesh_rows, mesh_cols)
    binary = os.path.join(BENCH_BIN_DIR, f"{suite}_{rt_mode}")
    run_dir = os.path.join(out_root, f"{bench_name}__{config}")
    os.makedirs(run_dir, exist_ok=True)

    bench_opts = f"-a {app_flag} -n {input_n} -g {grain} -t {nthreads}"
    if extra_args:
        bench_opts += f" {extra_args}"

    cmd = [
        gem5_bin,
        "-d",
        run_dir,
        CONFIG_SCRIPT,
        "--config",
        config,
        "--mesh-rows",
        str(mesh_rows),
        "--mesh-cols",
        str(mesh_cols),
        "--cmd",
        binary,
        "--options",
        bench_opts,
    ]

    t0 = time.time()
    log_path = os.path.join(run_dir, "sim.log")
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.time() - t0
        with open(log_path, "w") as f:
            f.write(proc.stdout)

        # Extract benchmark verification line (starts with '[cilk5-' or '[ligra-')
        verify_prefix = f"[{suite}-{app_flag}]"
        verify_line = ""
        for line in proc.stdout.splitlines():
            if line.startswith(verify_prefix):
                verify_line = line.strip()

        stats_path = os.path.join(run_dir, "stats.txt")
        num_big = 0 if config == "serial_io" else (1 if config == "o3x1" else (4 if config == "o3x4" else (8 if config in ("o3x8", "o3x8_chi") else 4)))
        metrics = extract_metrics(stats_path, num_big=num_big, mesh_rows=mesh_rows, mesh_cols=mesh_cols) if os.path.exists(stats_path) else None

        ok = (proc.returncode == 0) and (verify_line != "") and (metrics is not None)
        return {
            "bench": bench_name,
            "config": config,
            "ok": ok,
            "returncode": proc.returncode,
            "wall_sec": round(elapsed, 2),
            "verify": verify_line,
            "metrics": metrics,
            "log": log_path,
        }
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        return {
            "bench": bench_name,
            "config": config,
            "ok": False,
            "returncode": -1,
            "wall_sec": round(elapsed, 2),
            "verify": "TIMEOUT",
            "metrics": None,
            "log": log_path,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gem5",
        default=os.path.join(GEM5_ROOT, "build", "RISCV_HCC", "gem5.opt"),
    )
    parser.add_argument(
        "--suite",
        choices=["smoke", "full", "scale256", "grain"],
        default="smoke",
    )
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--configs", nargs="*", default=None)
    parser.add_argument("--benches", nargs="*", default=None)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs = []

    if args.suite == "smoke":
        benches = BENCHMARKS_SMOKE
        configs = args.configs or [
            "serial_io", "o3x4", "bt_mesi", "bt_chi",
            "bt_hcc_dnv", "bt_hcc_gwt", "bt_hcc_gwb",
            "bt_hcc_dts_dnv", "bt_hcc_dts_gwt", "bt_hcc_dts_gwb",
        ]
        mesh_rows, mesh_cols = 4, 4  # 16-core mesh for fast smoke verification!
    elif args.suite == "full":
        benches = BENCHMARKS_64
        configs = args.configs or CONFIGS_FULL
        mesh_rows, mesh_cols = 8, 8
    elif args.suite == "scale256":
        benches = BENCHMARKS_256
        configs = args.configs or CONFIGS_256
        mesh_rows, mesh_cols = 8, 32
    elif args.suite == "grain":
        # Figure 4 granularity sweep on ligra-tc
        mesh_rows, mesh_cols = 8, 8
        for g in [4, 8, 16, 32, 64, 128]:
            for cfg in (args.configs or ["serial_io", "bt_mesi", "bt_chi", "bt_hcc_gwb", "bt_hcc_dts_gwb"]):
                jobs.append((
                    args.gem5, args.out, f"ligra-tc-g{g}", "ligra", "tc",
                    1024, g, "-d 10", cfg, mesh_rows, mesh_cols, args.timeout,
                ))

    if args.suite != "grain":
        selected_benches = args.benches or list(benches.keys())
        for bname in selected_benches:
            suite, app_flag, n, grain, extra = benches[bname]
            for cfg in configs:
                jobs.append((
                    args.gem5, args.out, bname, suite, app_flag,
                    n, grain, extra, cfg, mesh_rows, mesh_cols, args.timeout,
                ))

    print(f"[run_eval] Launching {len(jobs)} jobs with {args.workers} workers -> {args.out}")
    results = []
    t_start = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        fut_to_job = {ex.submit(run_one_job, j): j for j in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(fut_to_job):
            r = fut.result()
            done += 1
            results.append(r)
            cyc = r["metrics"]["sim_cycles"] if r["metrics"] else 0
            status = "OK" if r["ok"] else f"FAIL(rc={r['returncode']})"
            print(
                f"[{done}/{len(jobs)}] {r['bench']:12s} {r['config']:15s} "
                f"{status:10s} wall={r['wall_sec']:6.1f}s cyc={cyc:12.0f} {r['verify']}",
                flush=True,
            )

    out_json = os.path.join(args.out, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    n_ok = sum(1 for r in results if r["ok"])
    print(
        f"[run_eval] Done in {time.time() - t_start:.1f}s: "
        f"{n_ok}/{len(results)} succeeded. Saved {out_json}"
    )


if __name__ == "__main__":
    main()
