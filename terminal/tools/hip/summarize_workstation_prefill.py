#!/usr/bin/env python3
"""Attribute the Qwen4-35B Workstation cold 8K CLI chunk from ROCProfiler CSV."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import statistics

from run_workstation_perf import sha256
from summarize_workstation_perf import cli, duration, merged, trace


# T=8191 (generation leaves the final prompt ID for Window). N, K and physical
# output stride are in elements. Order per half is checked against dispatch grids.
HC = [("hc.down", 256, 8192, 512), ("hc.up", 8192, 256, 16384), ("hc.inject", 4, 8192, 8)]
GDN = [("gdn.qkv", 8192, 2048, 8192), ("gdn.z", 4096, 2048, 8192),
       ("gdn.alpha", 32, 2048, 128), ("gdn.beta", 32, 2048, 128), ("gdn.out", 2048, 4096, 4096)]
QSA = [("qsa.k", 512, 2048, 1024), ("qsa.v", 512, 2048, 1024), ("qsa.q_gate", 8192, 2048, 16384),
       ("qsa.index_k", 128, 2048, 256), ("qsa.index_q", 512, 2048, 1024), ("qsa.out", 2048, 4096, 4096)]
MOE = [("moe.router", 256, 2048, 256), ("moe.shared_gate", 512, 2048, 512),
       ("moe.shared_up", 512, 2048, 512), ("moe.shared_down", 2048, 512, 4096)]
PLE = [("ple.key", 8192, 2048, 16384), ("ple.value", 2048, 2048, 4096)]


def rows(path):
    with path.open(newline="") as inp:
        return list(csv.DictReader(inp))


def name(r):
    symbol = r["Kernel_Name"].replace("(anonymous namespace)::", "").split("(", 1)[0]
    qualified, separator, template = symbol.partition("<")
    return qualified.rsplit("::", 1)[-1] + separator + template


def interval(row):
    return int(row["Start_Timestamp"]), int(row["End_Timestamp"])


def summarize(rs):
    intervals = [interval(r) for r in rs]
    if not intervals:
        return {"dispatches": 0, "sum_ns": 0, "union_ns": 0}
    return {"dispatches": len(rs), "sum_ns": duration(intervals), "union_ns": duration(merged(intervals))}


def resources(rs):
    fields = ("LDS_Block_Size", "Scratch_Size", "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count")
    return {k: sorted({int(r[k]) for r in rs}) for k in fields}


def energy(samples, begin, end, tokens):
    """Interpolate only within covered samples; do not bridge more than 0.5 s."""
    joules, covered = 0.0, 0
    for a, b in zip(samples, samples[1:]):
        t0, t1 = a["monotonic_ns"], b["monotonic_ns"]
        p0, p1 = a["power_uw"], b["power_uw"]
        lo, hi = max(begin, t0), min(end, t1)
        if lo >= hi or p0 is None or p1 is None or t1 - t0 > 500_000_000:
            continue
        watts = (p0 + (p1 - p0) * ((lo + hi) * 0.5 - t0) / (t1 - t0)) * 1e-6
        joules += watts * (hi - lo) * 1e-9
        covered += hi - lo
    return {"covered_ns": covered, "joules": joules if covered == end - begin else None,
            "joules_per_chunk_token": joules / tokens if covered == end - begin else None}


def tuning_rows(path):
    if path is None:
        return []
    lines = [s.split("#", 1)[0].split() for s in path.read_text().splitlines()]
    header, *entries = filter(None, lines)
    multiplier = {"STRATA_ROCBLAS_TUNING_V1": 2, "STRATA_ROCBLAS_TUNING_V2": 1}[header[0]]
    return [(mode, int(n), int(k), int(ldc) * multiplier, int(t), solution)
            for mode, n, k, ldc, t, solution in entries]


def ledger(root, table):
    log = (root / "engine.log").read_text()
    run, result = [json.loads((root / f"{key}.json").read_text()) for key in ("run", "result")]
    if run["case"] != "prefill8k" or result["exit_code"] or run["prompt_tokens"] != 8192:
        raise ValueError("expected a successful 8K generation trace")
    if run["source_commit"].startswith("024499326"):
        scoped = False
    elif run["source_commit"].startswith(("8458f69a", "89d9cfb27")):
        scoped = True
    else:
        raise ValueError("unknown Prefill projection policy")
    all_rows = sorted(rows(root / "trace/dispatch_kernel_trace.csv"), key=lambda r: int(r["Dispatch_Id"]))
    start = next(i for i, r in enumerate(all_rows) if name(r) == "embed_rows_kernel" and r["Grid_Size_Y"] == "8191")
    stop = max(i for i, r in enumerate(all_rows) if name(r).startswith("gr_write_kernel<") and r["Grid_Size_X"] == str(8191 * 8192))
    chunk = all_rows[start:stop + 1]
    begin, end = interval(chunk[0])[0], interval(chunk[-1])[1]
    compute = [r for r in chunk if r["Queue_Id"] == chunk[0]["Queue_Id"]]
    halves = [i for i, r in enumerate(compute) if name(r) == "gr_norm_rs_kernel"] + [len(compute)]
    if len(halves) != 81 or sum(name(r).startswith("moe_combine4_kernel<") for r in compute) != 40:
        raise ValueError("expected 40 layers and two HC reads per layer")

    groups = defaultdict(list)
    t = 8191
    # Refusals did not launch a GEMM. The supported cold CLI has one dispatch per
    # product. Validate the successful log sequence before mapping IDs to roles.
    diagnostic = re.findall(r"prefill gemm: (hipblas_default|rocblas_solution) (f16c|f16o|f32-out) solution=(-?\d+) status=0 T=(\d+) N=(\d+) K=(\d+) ldc=(\d+)", log)
    choices = [m for m in diagnostic if int(m[3]) == t]
    products = []
    for i, first in enumerate(halves[:-1]):
        layer, half = divmod(i, 2)
        block = compute[first:halves[i + 1]]
        gemms = [r for r in block if name(r).startswith("Cijk_")]
        specs = HC + (MOE if half else QSA if layer % 4 == 3 else GDN) + (PLE if i == 1 else [])
        if len(gemms) != len(specs):
            raise ValueError(f"unexpected GEMM count in layer {layer} half {half}")
        for (role, n, k, ldc), r in zip(specs, gemms, strict=True):
            tile_n, tile_t = map(int, re.search(r"_MT(\d+)x(\d+)x", name(r)).groups())
            wg = int(r["Workgroup_Size_X"])
            if (int(r["Grid_Size_X"]), int(r["Grid_Size_Y"]), int(r["Grid_Size_Z"])) != (
                    ((n + tile_n - 1) // tile_n) * wg, (t + tile_t - 1) // tile_t, 1):
                raise ValueError(f"unexpected grid for {role} in layer {layer}")
            mode = "f32-out" if role == "moe.router" else "f16o" if scoped and role == "gdn.qkv" else "f16c"
            products.append((role, mode, n, k, ldc, r))
    if "--trace-gemm" in run["argv"] and len(choices) != len(products):
        raise ValueError(f"GEMM diagnostics count {len(choices)} != {len(products)} dispatches")
    if table is not None and sha256(table) != run["tuning_sha256"]:
        raise ValueError("tuning table identity mismatch")
    candidates = tuning_rows(table)
    for i, (role, mode, n, k, ldc, row) in enumerate(products):
        actual = None
        if choices:
            path, actual_mode, sol, *shape = choices[i]
            if actual_mode != mode or tuple(map(int, shape)) != (t, n, k, ldc):
                raise ValueError(f"unexpected GEMM diagnostics for {role}: {choices[i]}")
            actual = (path, int(sol))
        groups[(role, mode, n, k, ldc, row["Kernel_Name"], actual)].append(row)

    by_gemm = []
    for (role, mode, n, k, ldc, kernel, actual), rs in groups.items():
        keys = [entry for entry in candidates if entry[:4] == (mode, n, k, ldc)]
        nearest = min(keys, key=lambda entry: (abs(t - entry[4]), entry[4]), default=None)
        by_gemm.append(dict(role=role, T=t, N=n, K=k, ldc_elements=ldc, operand_dtype="f16",
                            compute_dtype="f16" if mode == "f16c" else "f32",
                            result_dtype="f32" if mode == "f32-out" else "f16",
                            kernel=kernel, nearest_tuning_row=nearest, observed_api_choice=actual,
                            algorithmic_flops=2 * t * n * k * len(rs), resources=resources(rs), **summarize(rs)))

    others = defaultdict(list)
    for r in chunk:
        if name(r).startswith("Cijk_"):
            continue
        kernel = name(r)
        if kernel.startswith("moe_iq_kernel<"):
            stage = "gate_up_swiglu_h15" if kernel.split(", ")[1] == "true" else "down_h15"
            others[f"{stage}: {kernel}"].append(r)
        else:
            others[kernel].append(r)
    samples = [json.loads(line) for line in (root / "gpu.jsonl").read_text().splitlines()]
    in_chunk = [s for s in samples if begin <= s["monotonic_ns"] <= end]
    metrics = {}
    for key in ("power_uw", "sclk_hz", "mclk_hz", "temp_millic", "gpu_busy_pct", "vram_used_bytes", "power_cap_uw"):
        values = [s[key] for s in in_chunk if s[key] is not None]
        metrics[key] = dict(min=min(values), median=statistics.median(values), max=max(values)) if values else None
    timeline = trace(root / "trace", begin, end, None, False)
    timeline.pop("top_kernels_by_sum_ns")
    prompt_data = cli(log)
    prompt_data["generated_token_ids"] = [int(s) for s in re.search(r"Generated tokens: ([\d ]+)", log)[1].split()]
    return dict(run=run, result=result, cli=prompt_data, scope="chunk embed through last HC write; not the CLI whole-Prefill boundary",
                model_chunk_tokens=t, first_dispatch=int(chunk[0]["Dispatch_Id"]), last_dispatch=int(chunk[-1]["Dispatch_Id"]),
                queue_sums={q: summarize([r for r in chunk if r["Queue_Id"] == q]) for q in sorted({r["Queue_Id"] for r in chunk})},
                timeline=timeline, gemms=sorted(by_gemm, key=lambda r: (-r["sum_ns"], r["role"])),
                kernels=dict(sorted(((n, dict(resources=resources(rs), **summarize(rs))) for n, rs in others.items()),
                                    key=lambda pair: -pair[1]["sum_ns"])),
                energy={"scope": "sampled GPU board power over the chunk interval, not request energy",
                        "clock": "GPU trace translated to host monotonic clock by profiler; compare against raw sample times",
                        "samples_in_chunk": len(in_chunk), "samples": metrics, **energy(samples, begin, end, t)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--table", type=Path, help="archived tuning table; only used to infer requested choices")
    a = p.parse_args()
    print(json.dumps(ledger(a.run, a.table), indent=2))


if __name__ == "__main__":
    main()
