#!/usr/bin/env python3
"""Extract measured Window costs, graph dispatches, and phase energy estimates."""

import argparse
import csv
import itertools
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from run_workstation_perf import REF, sha256
from summarize_workstation_perf import cli, duration, merged

DRAFT_ROWS = re.compile(r"Decode window: pos=(\d+) width=(\d+) proposed=(\d+) accepted=(\d+) committed=(\d+) "
                        r"draft_ms=([\d.]+) verify_ms=([\d.]+) commit_ms=([\d.]+)")


def stats(xs):
    return {"n": len(xs), "min": min(xs), "median": statistics.median(xs), "mean": statistics.mean(xs), "max": max(xs)} if xs else None


def draft_rows(log):
    fields = ("pos", "width", "proposed", "accepted", "committed", "draft_ms", "verify_ms", "commit_ms")
    return [dict(zip(fields, [int(x) for x in m[:5]] + [float(x) for x in m[5:]], strict=True)) for m in DRAFT_ROWS.findall(log)]


def csv_rows(root, suffix):
    p, = root.glob(f"*_{suffix}.csv")
    with p.open(newline="") as f:
        yield from csv.DictReader(f)


def module(name):
    # The exporter does not report a code object filename. Only label symbols
    # whose owner or operation can be identified from the source.
    if m := re.search(r"moe_iq_kernel<\d+, (true|false),", name):
        return "moe_gate_up" if m[1] == "true" else "moe_down"
    for label, pat in (
        ("route_plan", r"route_and_plan"),
        ("moe_gate_up", r"native_gu_|swiglu_entries"), ("moe_down", r"native_down_"),
        ("moe_reduce", r"combine_vec4"), ("moe_activation_quant", r"swiglu.*quant"),
        ("gdn_commit", r"gdn_.*commit"), ("kv_commit", r"::append_layers"),
        ("commit_copy", r"copy_indexed_kernel"), ("gdn", r"gdn_"),
        ("qsa_score", r"block_scores_"), ("qsa_select", r"block_topk_"),
        ("qsa_attention", r"QsaAttn|Qsa.*Pools|attn_chunk_kernel"),
        ("qsa_kv", r"kv_append_q8_kernel"),
        ("hc", r"::gr_|::hc_"), ("draft_tap", r"tap_(?:gr|rows)_kernel"),
        ("draft_specific", r"conv_rms_quant|attn_part_gfx906|kv_ring_kernel|norm_rope_qk_kernel"),
        ("head_sampling", r"sampl"), ("embedding", r"embed_rows"),
        ("quant_activation", r"quantize_q8_1"),
        ("quant_projection", r"mmvq|mmvf|q8sm60::kernel"),
        ("gemm", r"Cijk_|Tensile|gemm"), ("copy_kernel", r"copyBuffer|copy_rows_strided"),
    ):
        if re.search(pat, name):
            return label
    return "unclassified"


def work(rows):
    groups = defaultdict(Counter)
    kernels = defaultdict(Counter)
    spans = []
    for row in rows:
        a, b = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        if b <= a:
            raise ValueError("nonpositive kernel interval")
        name = row["Kernel_Name"]
        key = module(name)
        groups[key].update({"dispatches": 1, "sum_ns": b-a})
        kernels[name].update({"dispatches": 1, "sum_ns": b-a})
        spans.append((a, b))
    u = merged(spans)
    ranked = sorted(kernels, key=lambda name: (-kernels[name]["sum_ns"], name))
    return {"dispatches": len(rows), "span_ns": u[-1][1]-u[0][0] if u else 0, "kernel_union_ns": duration(u),
            "kernel_sum_ns": duration(spans), "modules": dict(groups),
            "top_kernels_by_sum_ns": {name: kernels[name]["sum_ns"] for name in ranked[:12]},
            "kernel_symbols": {name: {"module": module(name), **kernels[name]} for name in ranked}}


def bounds(rows):
    return min(int(r["Start_Timestamp"]) for r in rows), max(int(r["End_Timestamp"]) for r in rows)


def build_graphs(root, widths, draft=False):
    launches = {r["Correlation_Id"]: int(r["Start_Timestamp"]) for r in csv_rows(root, "hip_api_trace")
                if r["Function"] == "hipGraphLaunch"}
    if not launches:
        raise ValueError("no HIP graph launches")
    kernel = list(csv_rows(root, "kernel_trace"))
    correlated = defaultdict(list)
    for row in kernel:
        if (cid := row["Correlation_Id"]) in launches:
            correlated[cid].append(row)
    targets = []
    for cid in sorted(correlated, key=launches.get):
        rows = correlated[cid]
        names = [r["Kernel_Name"] for r in rows]
        routes = sum("route_and_plan_256x8" in name for name in names)
        separate_commit = any("gdn_step_commit_layers_kernel" in name for name in names)
        if routes == 40:
            targets.append(("verify", cid, rows))
        elif separate_commit and not routes:
            targets.append(("commit", cid, rows))
    schedule = [(t, kind) for t in widths for kind in (("verify", "commit") if t > 1 else ("verify",))]
    expected = (["verify"] if draft else []) + [kind for _, kind in schedule]
    if [t[0] for t in targets] != expected:
        raise ValueError(f"target graph signature/order mismatch: saw {Counter(t[0] for t in targets)}, "
                         f"expected {Counter(expected)}; inspect raw CSV")
    groups = defaultdict(list)
    details = defaultdict(list)
    for (width, kind), (_, cid, rows) in zip(schedule, targets[int(draft):], strict=True):
        key = f"T{width}-{('self_commit' if width == 1 else kind)}"
        a, b = bounds(rows)
        groups[key].extend(rows)
        details[key].append({"correlation_id": cid, "host_launch_ns": launches[cid], "first_dispatch_ns": a,
                                 "last_dispatch_end_ns": b, "gpu_dispatch_span_ns": b-a, "dispatches": len(rows)})
    out = {key: {**work(rows), "span_ns": stats([g["gpu_dispatch_span_ns"] for g in details[key]]),
                 "dispatches_per_launch": stats([g["dispatches"] for g in details[key]]), "launches": details[key]}
           for key, rows in sorted(groups.items())}
    if draft:
        first, last = bounds(targets[0][2])[1], bounds(targets[-1][2])[1]
        target_ids = {cid for _, cid, _ in targets}
        between = [r for r in kernel if first <= int(r["Start_Timestamp"]) and int(r["End_Timestamp"]) <= last
                   and r["Correlation_Id"] not in target_ids]
        out["between_anchor_and_last_target_non_target_graph_or_eager"] = work(between)
        other_graph_ids = sorted({r["Correlation_Id"] for r in between if r["Correlation_Id"] in launches},
                                 key=launches.get)
        out["non_target_graphs_between_anchor_and_last_target"] = [
            {"correlation_id": cid, **work(correlated[cid])} for cid in other_graph_ids]
    # Graph records can include copy kernels but not all transfers. The raw
    # memory-copy CSV is retained separately; these are kernel records only.
    return out


def energy(samples, start, end, rows):
    times = [s["monotonic_ns"] for s in samples]
    if not times[0] <= start < end <= times[-1]:
        return {"estimate_available": False, "reason": "samples do not bracket the phase"}
    averaged = {}
    max_gap = 0
    for key, scale in (("power_uw", 1e6), ("sclk_hz", 1e6), ("mclk_hz", 1e6), ("gpu_busy_pct", 1)):
        total = 0.0
        for a, b in itertools.pairwise(samples):
            ta, tb = a["monotonic_ns"], b["monotonic_ns"]
            lo, hi = max(ta, start), min(tb, end)
            if lo >= hi:
                continue
            max_gap = max(max_gap, tb-ta)
            va, vb = a[key], b[key]
            if va is None or vb is None:
                total = None
                break
            total += (hi-lo) * (va + (vb-va)*(0.5*(hi+lo)-ta)/(tb-ta))
        averaged[key] = total / (end-start) / scale if total is not None else None
    phase = [s for s in samples if start <= s["monotonic_ns"] <= end]
    watts = averaged["power_uw"]
    seconds = (end-start)/1e9
    return {"estimate_available": watts is not None, "start_ns": start, "end_ns": end, "seconds": seconds,
                "samples_in_phase": len(phase), "max_sample_gap_ms": max_gap/1e6, "average_w": watts,
                "average_sclk_mhz": averaged["sclk_hz"], "average_mclk_mhz": averaged["mclk_hz"],
                "average_busy_pct": averaged["gpu_busy_pct"], "rows": rows, "joules": watts*seconds if watts is not None else None,
                "joules_per_row": watts*seconds/rows if watts is not None else None,
                "peak_celsius": {k: max(values)/1000 if (values := [s[k] for s in phase if s[k] is not None]) else None
                              for k in ("edge_millic", "junction_millic", "hbm_millic")}}


def generated(log):
    return [int(t) for t in re.search(r"^Generated tokens:(.*)$", log, re.MULTILINE)[1].split()]


def summarize_run(root):
    run = json.loads((root / "run.json").read_text())
    process = json.loads((root / "process.json").read_text())
    if process["returncode"] or process["stop_reason"]:
        raise ValueError(f"{root}: run did not complete: {process}")
    log = (root / "engine.log").read_text()
    samples = [json.loads(line) for line in (root / "gpu.jsonl").read_text().splitlines()]
    case = run["case"]
    out = {"case": case, "cli": cli(log), "process": process,
           "peak_sampled_vram_bytes": max((s["vram_used_bytes"] or 0 for s in samples), default=None),
           "all_sampled_caps_125w": all(s["power_cap_uw"] == 125_000_000 for s in samples)}
    if out["cli"].get("experts") != {"resident": 10240, "total": 10240} or not out["all_sampled_caps_125w"]:
        raise ValueError(f"{root}: full expert residency and 125 W are required")
    if "262144 logical cells, 32768 resident cells" not in log:
        raise ValueError(f"{root}: expected Workstation KV capacities")
    prompt = out["cli"]["prompt"]
    if prompt["new_tokens"] != run["prompt_tokens"] or prompt["reused_tokens"] != 0:
        raise ValueError(f"{root}: expected the full cold prompt")
    if case.startswith("fixed"):
        counts = re.findall(r"Fixed Window cost: T=(\d+) rounds=(\d+) mean_ms=([\d.]+)", log)
        cycles = run["rows_or_generation_budget"] // 36
        if [(int(w), int(n)) for w, n, _ in counts] != [(t, cycles-1) for t in range(1, 9)]:
            raise ValueError("incomplete fixed Window cycle")
        out["fixed_steady_host_by_width"] = {w: {"rounds": int(n), "mean_ms": float(ms),
                                                  "rows_per_second": int(w)*1000/float(ms)} for w, n, ms in counts}
        if case.endswith("trace"):
            out["graph_dispatch"] = build_graphs(root / "trace", list(range(1, 9))*cycles)
        else:
            receipt = {}
            for m in process["log_receipts"]:
                receipt.setdefault(m["prefix"], m["monotonic_ns"])
            out["mixed_window_phase_energy"] = {
                "boundary": "line_receipt_after_prefill_to_first_cycle_summary; includes graph captures and logits writes",
                **energy(samples, receipt["Prefill with workspace loan and final head:"],
                         receipt["Fixed Window cost:"], 36*cycles)}
    else:
        rows = draft_rows(log)
        decode = out["cli"]["decode"]
        acceptance = out["cli"]["draft_acceptance"]
        tokens = generated(log)
        if (len(rows) != decode["windows"] or len(tokens) != decode["tokens"] or
                len(tokens) != sum(r["committed"] for r in rows) or
                any(sum(r[k] for r in rows) != acceptance[k] for k in ("accepted", "proposed"))):
            raise ValueError("DFlash2 timing rows and CLI totals differ")
        out["windows"] = rows
        out["generated_tokens"] = tokens
        out["draft_host_by_width"] = {str(w): {k: stats([r[k] for r in rows if r["width"] == w])
                                               for k in ("draft_ms", "verify_ms", "commit_ms", "committed",
                                                         "proposed", "accepted")}
                                      for w in sorted({r["width"] for r in rows})}
        if case.endswith("trace"):
            out["graph_dispatch"] = build_graphs(root / "trace", [r["width"] for r in rows], draft=True)
            if case == "draft-first-trace" and (len(rows) != 1 or (rows[0]["width"], rows[0]["committed"]) != (8, 8)):
                out["unexpected_first_round"] = True
        else:
            end, = (m["monotonic_ns"] for m in process["log_receipts"] if m["prefix"] == "Generated tokens:")
            start = end - round(decode["seconds"]*1e9)
            joules = energy(samples, start, end, len(tokens))
            per_token = joules.pop("joules_per_row", None)
            out["draft_generation_energy"] = {"boundary": "generated_ids_line_receipt_minus_engine_decode_seconds",
                                              **joules, "joules_per_committed_token": per_token}
    return out


def compare_runs(root, timing=None, profiled=None):
    if timing is None:
        timing = summarize_run(root / "draft-timing")
    profiled_ids = profiled["generated_tokens"] if profiled else []
    profiled_widths = [r["width"] for r in profiled["windows"]] if profiled else []
    historical = REF / "stage-i-perf"
    archived = generated((historical / "draft8k-timing/engine.log").read_text())
    current = timing["generated_tokens"]
    baseline = historical / "dense-results/scoped/calibration-w1-candidate/logits.f32"
    probe = root / "fixed-trace/logits.f32"
    row_bytes = 248320*4
    reference_hash = sha256(baseline)
    if reference_hash != "0cdb031f98b27d4f0aa0cf7fe1151a783e61c7fadf03c8589a3c9da03726187a":
        raise ValueError("archived calibration T=1 logits hash does not match")
    if probe.stat().st_size != 109*row_bytes or baseline.stat().st_size != 257*row_bytes:
        raise ValueError("fixed logits dimensions do not match recorded prompt and continuation")
    with baseline.open("rb") as ref, probe.open("rb") as measured:
        differences = [i for i in range(109) if ref.read(row_bytes) != measured.read(row_bytes)]
    run = json.loads((root / "fixed-trace/run.json").read_text())
    reference_executable_sha256 = "cd9ee8b113ae4d7f9ba924ea07934a54b397998ab96e9f3780f3e3bf6343800c"
    return {"schema_version": 1, "task_id": run["task_id"],
            "fixed_logits_comparison": {"reference": str(baseline), "reference_sha256": reference_hash,
                                        "same_executable": run["executable_sha256"] == reference_executable_sha256,
                                        "scope": "Historical T=1 byte comparison, not an independent FP32 reference.",
                                        "trace_sha256": sha256(probe), "compared_rows": 109,
                                        "different_row_indices": differences},
            "dflash2_accuracy": {"same_ids_as_stage_i_timing": current == archived,
                                "first_different_id_index_vs_stage_i": next(
                                    (i for i, (a, b) in enumerate(zip(current, archived, strict=False)) if a != b), None),
                                "profiled_case": profiled["case"] if profiled else None,
                                "profiled_token_count": len(profiled_ids),
                                "same_ids_for_profiled_prefix": current[:len(profiled_ids)] == profiled_ids if profiled else None,
                                "same_widths_for_profiled_prefix": (
                                    [r["width"] for r in timing["windows"][:len(profiled_widths)]] == profiled_widths
                                    if profiled else None)}}


def summarize_archive(root):
    completed, failed = {}, {}
    for case in ("fixed-timing", "draft-timing", "fixed-trace", "draft-trace", "draft-first-trace"):
        path = root / case
        if not (path / "process.json").exists():
            continue
        try:
            completed[case] = summarize_run(path)
        except ValueError as exc:
            failed[case] = {"process": json.loads((path / "process.json").read_text()), "summary_error": str(exc),
                            "logged_dflash_windows": draft_rows((path / "engine.log").read_text())}
    comparison = None
    if {"fixed-trace", "draft-timing"} <= completed.keys():
        comparison = compare_runs(root, completed["draft-timing"], completed.get("draft-trace") or
                                  completed.get("draft-first-trace"))
    return {"archive": str(root), "completed": completed, "failed": failed, "comparison": comparison}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--archive", action="store_true", help="summarize completed arms and record failures without writing files")
    mode.add_argument("--compare", action="store_true", help="show available output comparisons")
    a = p.parse_args()
    if a.archive or a.compare:
        result = summarize_archive(a.directory)
        if a.compare:
            result = result["comparison"]
    else:
        result = summarize_run(a.directory)
    print(json.dumps(result, indent=2, allow_nan=False))
