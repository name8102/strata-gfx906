#!/usr/bin/env python3
"""Collect Window and DFlash2 probes on an idle Workstation, without a build or service."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from run_workstation_perf import GPU, HTTP, MODEL, REF, sample, sha256
from summarize_workstation_windows import compare_runs, draft_rows, summarize_run

STAGE_I = REF / "stage-i-perf"
ENGINE = STAGE_I / "dense-build/strata-qkv-f32"
ENGINE_SHA = "cd9ee8b113ae4d7f9ba924ea07934a54b397998ab96e9f3780f3e3bf6343800c"
BUILD_COMMIT = "8458f69a33a44d09716c0ff74b863b88914f783c"
BASE = "89d9cfb27797adc44412024b75cbd0226a4cc3e4"
ENGINE_TREE = "6e7e4c09434b1ae5cf071e339eaabab05def8504"
CAL = Path("/home/charl/.cache/workstation-inference/gfx906-20261209")
CASES = ("fixed-timing", "draft-timing", "fixed-trace", "draft-trace")
STAGE_III_CASES = CASES[:-1]
STAGE_III = REF / "stage-ii-qsa-dot4-model"
STAGE_III_BUILD = {
    "engine_base_commit": "7a3d149e903ab396de32de20057a60b50fbbb9b9",
    "engine_tree": "4420220b7c25635837c009fa6e70ac536f5fa2a3",
    "build_source_commit": "c37697c04eeb47826a6a11da1e8258f3d9db6a96",
    "executable_sha256": "b58a2b0ed370d0afbc270066aa033b74cb556152b20ff9c8910bc8a4a6f247b8",
}
RECEIPTS = ("Prefill with workspace loan and final head:", "Fixed Window cost:", "Generated tokens:")


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"unexpected SHA256: {path}")
    return path


def engine_identity(stage_iii):
    if stage_iii:
        path = STAGE_III / "identity.json"
        identity = json.loads(path.read_text())
        for key in ("engine_tree", "executable_sha256", "source_commit"):
            expected = STAGE_III_BUILD["build_source_commit" if key == "source_commit" else key]
            if identity[key] != expected:
                raise ValueError(f"unexpected {key} in {path}")
        record = {**STAGE_III_BUILD, "identity_file": str(path), "identity_sha256": sha256(path)}
        engine = STAGE_III / "build/strata"
    else:
        if (ENGINE.parent / "source-commit").read_text().strip() != BUILD_COMMIT:
            raise ValueError("unexpected Stage I build commit")
        record = {"engine_base_commit": BASE, "engine_tree": ENGINE_TREE, "build_source_commit": BUILD_COMMIT,
                  "executable_sha256": ENGINE_SHA}
        engine = ENGINE
    return checked(engine, record["executable_sha256"]), record


def plan(case, out, timeout, stage_iii=False):
    fixed = case.startswith("fixed")
    profile = case.endswith("trace")
    config = MODEL / "strata/Abliterated-GSQ-RCO-IQ3_XXS"
    precision = REF / "strata-precision-i.P6RnIAwo"
    engine, identity = engine_identity(stage_iii)
    argv = [str(engine), "--max-context", "262144", "--kv-resident", "32768", "--vram-reserve-mib", "448"]
    files = {
        "--pack": config / "pack",
        "--native": config / "trunk.gguf",
        "--ple-gguf": MODEL / "source/GSQ-RCO-PLE-BF16/Qwen4-35B-A3B-ngram-BF16.gguf",
        "--expert-profile": config / "expert-profile.bin",
        "--rocblas-tuning": checked(REF / "strata-vertical-phase1.Mmx2CxTf/physical-pitch-v1.txt",
                                    "17eb8b46cd92c151db32d9b166f96b90c35f77be05cf1fc817339c52667a7bbb"),
        "--tokens-file": checked(CAL / "calibration.tokens" if fixed else HTTP / "paired/history-8192.tokens",
                                 "a3929c86aa280ccef2b815e0fc1eff313a7dc51e7969a66754cf23d89c91928a" if fixed else
                                 "cc3ff902e93f3cc0b2d85147222006fee51606764e5bd69bcb11ab777ad303da"),
    }
    follow = ""
    follow_sha = None
    # The failed 128-token trace finished its first full T=8 round. An
    # eight-token budget retains that same graph but stops before round two.
    rows = 8 if case == "draft-first-trace" else 128
    if fixed:
        seed_path = checked(CAL / "calibration-follow.tokens",
                            "dd1d2e6f6ffdf4f1cbcbb8a3adc0daf9f901a5359ef92464719dff4f528f23b1")
        seed = seed_path.read_text().split()
        # Each cycle consumes exactly 36 rows. Only the shorter trace writes logits.
        rows = 36 * (3 if profile else 20)
        follow = "".join(f"{seed[i % len(seed)]}\n" for i in range(rows))
        follow_sha = hashlib.sha256(follow.encode()).hexdigest()
        expected_follow_sha = ("6cc61f10cafc7dee76b318e3866411cee45bdb33973d4d4e27553a1dfd70ec46" if profile else
                               "37bc1a187d8f915381ffb62f8cb5a443c59a2675c8e4600633a6aadc4d1d9f15")
        if follow_sha != expected_follow_sha:
            raise ValueError("generated follow tokens do not match the archived workload")
        argv += ["--window-cycle", "--follow-file", str(out / "follow.tokens"),
                 "--logits-file", str(out / "logits.f32") if profile else "/dev/null"]
    else:
        files.update({"--draft-model": checked(MODEL / "strata/DFlash2/dflash2.pack",
                                                "d6676db4a3979dc9ab930a7caec7c83928e9063f259180e05d90ca2d3b48e629"),
                      "--draft-vocab": checked(HTTP / "terminal/data/draft_vocab.bin",
                                               "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91")})
        argv += ["--window-width", "8", "--max-new", str(rows), "--draft-conf", "0.55", "--decode-timing"]
    for key, path in files.items():
        argv.extend((key, str(path.resolve(strict=True))))
    rocprof = None
    if profile:
        toolchain = precision / "toolchain.txt"
        rocm = next(s.split("=", 1)[1] for s in toolchain.read_text().splitlines() if s.startswith("CMAKE_PREFIX_PATH:"))
        rocprof = (Path(rocm) / "bin/rocprofv3").resolve(strict=True)
        argv = [str(rocprof), "--hip-runtime-trace", "--kernel-trace", "--memory-copy-trace",
                "--output-format", "csv", "-d", str(out / "trace"), "-o", "dispatch", "--", *argv]
    else:
        argv = ["stdbuf", "-oL", *argv]
    record = {"schema_version": 1, "task_id": "stage-iii-window" if stage_iii else "stage-ii-a-window", "case": case,
              **identity, "runner_sha256": sha256(Path(__file__)),
              "summary_tool_sha256": sha256(Path(__file__).with_name("summarize_workstation_windows.py")),
              "rocprof_sha256": sha256(rocprof) if rocprof else None,
              "argv": ["numactl", "--cpunodebind=0", "--membind=0", *argv],
              "env": {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"], "LC_ALL": "C"},
              "timeout_seconds": timeout, "gpu_bdf": GPU.name, "power_cap_watts": 125,
              "prompt_tokens": 8192, "rows_or_generation_budget": rows,
              "inputs": {key: {"path": str(path.resolve()), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                         for key, path in files.items() if path.is_file()},
              "model_identity_record": str(precision / "weight-identity.json"),
              "pack_index_sha256": sha256(files["--pack"] / "index.txt"),
              "follow_sha256": follow_sha}
    for key in ("--tokens-file", "--rocblas-tuning", "--draft-vocab", "--draft-model"):
        if key in files:
            record["inputs"][key]["sha256"] = sha256(files[key])
    return record, follow


def dump(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def run(out, record, follow, paths):
    production = subprocess.check_output(["systemctl", "show", "strata.service", "-p", "ActiveState", "--value"],
                                         text=True, timeout=10).strip()
    initial = sample(paths)
    if (production != "inactive" or initial["power_cap_uw"] != 125_000_000 or initial["gpu_busy_pct"] != 0
            or initial["vram_used_bytes"] is None or initial["vram_used_bytes"] >= 100_000_000):
        raise RuntimeError(f"expected inactive strata.service and idle MI50 at 125 W: {production}, {initial}")
    if shutil.disk_usage(out.parent).free < 5 * 1024**3:
        raise RuntimeError("need 5 GiB free before each run (including 1 GiB archive allowance)")
    out.mkdir()
    if follow:
        (out / "follow.tokens").write_text(follow)
    dump(out / "run.json", {**record, "initial_samples": initial, "production_state": production})
    markers = []
    stop = None
    start = time.monotonic()
    with (out / "engine.log").open("wb") as log, (out / "gpu.jsonl").open("w", buffering=1) as gpu:
        proc = subprocess.Popen(record["argv"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True, env=record["env"])

        def copy_log():
            for raw in proc.stdout:
                stamp = time.monotonic_ns()
                log.write(raw)
                for prefix in RECEIPTS:
                    if raw.startswith(prefix.encode()):
                        markers.append({"prefix": prefix, "monotonic_ns": stamp})
                        break

        reader = threading.Thread(target=copy_log)
        reader.start()
        try:
            while proc.poll() is None:
                row = sample(paths)
                gpu.write(json.dumps(row) + "\n")
                if row["power_cap_uw"] != 125_000_000:
                    stop = "power cap is not 125 W"
                    break
                if time.monotonic() - start >= record["timeout_seconds"]:
                    stop = "timeout"
                    break
                time.sleep(0.05)
            # Keep sampling through process exit so phase interpolation has an outer point.
            final = sample(paths)
            gpu.write(json.dumps(final) + "\n")
            if final["power_cap_uw"] != 125_000_000:
                stop = "power cap is not 125 W"
        finally:
            if proc.poll() is None or stop:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                # Kill any remaining group members, including a profiler's child.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            rc = proc.wait()
            reader.join(timeout=5)
            if reader.is_alive():
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                reader.join()
            proc.stdout.close()
            dump(out / "process.json", {"returncode": rc, "wall_seconds": time.monotonic() - start,
                                        "stop_reason": stop, "log_receipts": markers})
    if rc or stop:
        raise RuntimeError(f"{out}: {stop or f'exit {rc}'}; see engine.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new archive, or existing archive when retrying the draft trace")
    parser.add_argument("--timeout", type=int, default=75, help="per-case deadline in seconds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retry-draft-first", action="store_true",
                      help="add only an eight-token draft-first-trace arm to an incomplete Stage II archive")
    mode.add_argument("--stage-iii", action="store_true",
                      help="use the archived QSA DOT4 build; skip the known-stalling natural draft trace")
    parser.add_argument("--plan", action="store_true", help="resolve and verify inputs without GPU access or writes")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.retry_draft_first:
        if not out.is_dir() or (out / "draft-first-trace").exists():
            parser.error("need an existing archive without a draft-first-trace result")
        status = [json.loads((out / case / "process.json").read_text()) for case in CASES]
        if any(r["returncode"] or r["stop_reason"] for r in status[:-1]) or status[-1]["stop_reason"] != "timeout":
            parser.error("retry requires the three completed arms and a timed-out draft-trace")
        rounds = draft_rows((out / "draft-trace/engine.log").read_text())
        if [(r["width"], r["committed"]) for r in rounds] != [(8, 8)]:
            parser.error("the timed-out trace must show exactly one completed full T=8 round")
        cases = ("draft-first-trace",)
    else:
        if out.exists() or not out.parent.is_dir():
            parser.error("use a new output directory with an existing parent")
        cases = STAGE_III_CASES if args.stage_iii else CASES
    plans = {case: plan(case, out / case, args.timeout, args.stage_iii) for case in cases}
    if args.plan:
        print(json.dumps([record for record, _ in plans.values()], indent=2))
        return

    def terminated(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminated)
    signal.signal(signal.SIGHUP, terminated)
    with open("/tmp/mi50.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hw, = GPU.glob("hwmon/hwmon*")
        paths = {"vram_used_bytes": GPU / "mem_info_vram_used", "gpu_busy_pct": GPU / "gpu_busy_percent",
                 "power_cap_uw": hw / "power1_cap", "power_uw": hw / "power1_input",
                 "edge_millic": hw / "temp1_input", "junction_millic": hw / "temp2_input", "hbm_millic": hw / "temp3_input",
                 "sclk_hz": hw / "freq1_input", "mclk_hz": hw / "freq2_input"}
        if not args.retry_draft_first:
            out.mkdir()
            dump(out / "plan.json", [record for record, _ in plans.values()])
        for case, (record, follow) in plans.items():
            print(f"{case}: {out / case}", flush=True)
            run(out / case, record, follow, paths)
    summaries = {case: summarize_run(out / case) for case in plans}
    for case, summary in summaries.items():
        dump(out / case / "summary.json", summary)
    if not args.retry_draft_first:
        dump(out / "comparison.json", compare_runs(out, summaries["draft-timing"], summaries.get("draft-trace")))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
