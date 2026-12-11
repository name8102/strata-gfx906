#!/usr/bin/env python3
"""Summarize CLI timings and ROCProfiler CSV intervals without equating them."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import statistics


NUMBER = r"([\d.eE+-]+)"


def draft_rows(log):
    pattern = (r"Decode window: pos=(\d+) width=(\d+) proposed=(\d+) accepted=(\d+) committed=(\d+) "
               r"draft_ms=" + NUMBER + r" (?:verify_ms=" + NUMBER + r" commit_ms=" + NUMBER +
               r"|verify_commit_ms=" + NUMBER + r")")
    names = ("pos", "width", "proposed", "accepted", "committed", "draft_ms", "verify_ms", "commit_ms", "verify_commit_ms")
    for m in re.finditer(pattern, log):
        yield {key: (int(value) if i < 5 else float(value))
               for i, (key, value) in enumerate(zip(names, m.groups(), strict=True)) if value is not None}


def cli(log):
    result = {}
    if m := re.search(r"Prefill with workspace loan and final head: (\d+) tokens in " + NUMBER +
                      r" s \([^)]+\); (\d+) reused", log):
        result["prompt"] = dict(boundary="fixed_prefill_through_final_head", new_tokens=int(m[1]),
                                seconds=float(m[2]), reused_tokens=int(m[3]))
    if m := re.search(r"Prompt with first Window and draft context: (\d+) new tokens, (\d+) reused, in " + NUMBER, log):
        result["prompt"] = dict(boundary="generation_through_first_pick_and_optional_draft_context",
                                new_tokens=int(m[1]), reused_tokens=int(m[2]), seconds=float(m[3]))
    if m := re.search(r"(Graph|Eager) T=(\d+) fixed-token Window: (\d+) tokens in " + NUMBER, log):
        result["decode"] = dict(boundary="fixed_verify_and_commit_including_first_call",
                                execution=m[1], width=int(m[2]), tokens=int(m[3]), seconds=float(m[4]))
    if m := re.search(r"Generated (\d+) tokens in " + NUMBER + r" s \([^)]+\), (\d+) windows", log):
        result["decode"] = dict(boundary="generation_after_first_pick_through_final_context_and_readback",
                                tokens=int(m[1]), seconds=float(m[2]), windows=int(m[3]))
    if m := re.search(r"DFlash2 accepted (\d+)/(\d+) proposed tokens", log):
        result["draft_acceptance"] = dict(accepted=int(m[1]), proposed=int(m[2]))
    if m := re.search(r"Prefill KV: H2D (\d+) bytes, D2H (\d+) bytes, layer input wait " + NUMBER, log):
        result["prefill_kv"] = dict(staged_h2d_bytes=int(m[1]), staged_d2h_bytes=int(m[2]),
                                    input_wait_event_sum_ms=float(m[3]), final_join_ms=None)
    if m := re.search(r"(\d+)/(\d+) resident experts", log):
        result["experts"] = dict(resident=int(m[1]), total=int(m[2]))
    for key, n in (("prompt", "new_tokens"), ("decode", "tokens")):
        if (phase := result.get(key)) and phase["seconds"] > 0:
            phase["tokens_per_second"] = phase[n] / phase["seconds"]
    sums = defaultdict(Counter)
    for row in draft_rows(log):
        group = sums[row.pop("width")]
        del row["pos"]
        group["windows"] += 1
        group.update(row)
    if sums:
        result["decode_host_interval_sums_by_width"] = dict(sorted(sums.items()))
        if result.get("decode", {}).get("windows") != sum(s["windows"] for s in sums.values()):
            result["decode_timing_incomplete"] = True
    return result


def merged(spans):
    union = []
    for a, b in sorted(spans):
        if union and a <= union[-1][1]:
            union[-1] = (union[-1][0], max(b, union[-1][1]))
        else:
            union.append((a, b))
    return union


def duration(spans):
    return sum(b - a for a, b in spans)


def overlap(xs, ys):
    i = j = total = 0
    while i < len(xs) and j < len(ys):
        a, b = xs[i]
        c, d = ys[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def trace(root, start, end, copy_stream, graph_launches):
    def rows(paths):
        for path in paths:
            with path.open(newline="") as f:
                yield from csv.DictReader(f)

    kernel_files = sorted(root.rglob("*kernel_trace.csv"))
    copy_files = sorted(root.rglob("*memory_copy_trace.csv"))

    def clip(row):
        a, b = (int(row[k]) for k in ("Start_Timestamp", "End_Timestamp"))
        return (max(a, start) if start is not None else a, min(b, end) if end is not None else b)

    kernel = []
    kernels = Counter()
    # Current exporter omits PID on kernel records; use a single-process trace.
    launches = {}
    if graph_launches:
        api_files = sorted(root.rglob("*hip_api_trace.csv")) + sorted(root.rglob("*hip_runtime_trace.csv"))
        if not api_files:
            raise ValueError("Graph grouping requires the ROCProfiler HIP API CSV")
        for row in rows(api_files):
            if row["Function"] == "hipGraphLaunch":
                launches[row["Correlation_Id"]] = int(row["Start_Timestamp"])
    graphs = defaultdict(list)
    for row in rows(kernel_files):
        a, b = clip(row)
        if a < b:
            kernel.append((a, b))
            kernels[row["Kernel_Name"]] += b - a
            cid = row["Correlation_Id"]
            if cid in launches:
                graphs[cid].append((a, b))

    copies = defaultdict(list)
    copy_bytes = defaultdict(list)
    for row in rows(copy_files):
        if copy_stream is not None and row["Stream_Id"] != copy_stream:
            continue
        a, b = clip(row)
        if a < b:
            key = f'{row["Stream_Id"]}:{row["Direction"]}'
            copies[key].append((a, b))
            whole_record = (a, b) == (int(row["Start_Timestamp"]), int(row["End_Timestamp"]))
            copy_bytes[key].append(int(row["Bytes"]) if whole_record and row.get("Bytes") else None)
    if copy_stream is not None and not copies:
        raise ValueError(f"no copy records for stream {copy_stream} in the selection")
    ku = merged(kernel)
    cu = merged(span for values in copies.values() for span in values)
    gpu = merged(ku + cu)
    if not gpu:
        raise ValueError("no GPU intervals in the selected ROCProfiler CSV records")
    span = gpu[-1][1] - gpu[0][0]
    result = {"scope": "whole_process_including_load" if start is None else "explicit_timestamp_clip",
              "start_ns": start, "end_ns": end, "copy_stream_filter": copy_stream,
              "recorded_span_ns": span, "recorded_union_ns": duration(gpu),
              "gap_with_no_record_ns": span - duration(gpu), "critical_path_ns": None,
              "kernel_dispatches": len(kernel) if kernel_files else None,
              "kernel_sum_ns": duration(kernel) if kernel_files else None,
              "kernel_union_ns": duration(ku) if kernel_files else None,
              "kernel_and_copy_overlap_ns": overlap(ku, cu) if kernel_files and copy_files else None,
              "top_kernels_by_sum_ns": dict(kernels.most_common(20)), "copies_by_stream_and_direction": {}}
    for key, values in sorted(copies.items()):
        u = merged(values)
        ns = duration(u)
        both = overlap(ku, u)
        result["copies_by_stream_and_direction"][key] = dict(
            copies=len(values), sum_ns=duration(values), union_ns=ns,
            overlap_with_kernel_ns=both if kernel_files else None,
            outside_kernel_union_ns=ns - both if kernel_files else None,
            bytes=sum(copy_bytes[key]) if all(v is not None for v in copy_bytes[key]) else None)
    if graph_launches:
        samples = []
        for cid, values in sorted(graphs.items(), key=lambda pair: launches[pair[0]]):
            u = merged(values)
            samples.append(dict(correlation_id=cid, hip_launch_start_ns=launches[cid],
                                first_dispatch_ns=u[0][0], last_dispatch_end_ns=u[-1][1],
                                span_ns=u[-1][1] - u[0][0], kernel_union_ns=duration(u),
                                kernel_sum_ns=duration(values), dispatches=len(values)))
        result["correlated_hip_graph_launches"] = samples
        result["graph_span_median_ns"] = statistics.median(s["span_ns"] for s in samples) if samples else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, help="engine.log or an archived CLI log")
    p.add_argument("--trace", type=Path, help="one process's ROCProfiler CSV directory")
    p.add_argument("--start-ns", type=int, help="independently identified start in profiler clock domain")
    p.add_argument("--end-ns", type=int, help="independently identified end in profiler clock domain")
    p.add_argument("--copy-stream", help="filter copies only to an independently identified Stream_Id")
    p.add_argument("--graph-launches", action="store_true",
                   help="group correlated kernels by hipGraphLaunch; a launch is not necessarily an entire Window")
    a = p.parse_args()
    if not (a.log or a.trace):
        p.error("give --log and/or --trace")
    if (a.start_ns is None) != (a.end_ns is None) or (a.start_ns is not None and a.start_ns >= a.end_ns):
        p.error("give both clip bounds with start < end")
    if (a.start_ns is not None or a.copy_stream is not None or a.graph_launches) and not a.trace:
        p.error("clip, stream and graph options require --trace")
    result = {}
    if a.log:
        result["cli"] = cli(a.log.read_text())
        for name in ("run", "result"):
            path = a.log.with_name(name + ".json")
            if path.is_file():
                result[name] = json.loads(path.read_text())
    if a.trace:
        result["trace"] = trace(a.trace, a.start_ns, a.end_ns, a.copy_stream, a.graph_launches)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
