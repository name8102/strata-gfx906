#!/usr/bin/env python3
"""Run one isolated Workstation CLI performance case (never the server)."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


REF = Path("/data/llm-reference")
PRECISION = REF / "strata-precision-i.P6RnIAwo"
HTTP = REF / "strata-http.AM67IYet"
MODEL = Path("/data/models/qwen4-35b-a3b")
GPU = Path("/sys/bus/pci/devices/0000:19:00.0")
BASE = "024499326e7aedd3706162619851ab8bdba080ae"
BASE_SHA256 = "0b9784835064b1354571f086633d777764b0f9160eb1cf4a544d9150bc150591"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample(paths):
    row = {"monotonic_ns": time.monotonic_ns()}
    for key, path in paths.items():
        try:
            row[key] = int(path.read_text())
        except (OSError, ValueError):
            row[key] = None
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("prefill8k", "greedy8k", "fixed1", "fixed8", "draft8k", "long256k", "qsa8k", "qsa8k-prefix"))
    p.add_argument("out", type=Path, help="new output directory, e.g. /data/llm-reference/stage-i-perf/prefill8k-normal")
    p.add_argument("--mode", choices=("normal", "timing", "trace"), default="normal",
                   help="timing: CLI diagnostics for greedy8k/draft8k/long256k; trace: rocprofv3 and those diagnostics")
    p.add_argument("--engine", type=Path, default=PRECISION / "build/strata")
    p.add_argument("--source-commit", help="source identity (required when overriding --engine)")
    p.add_argument("--rocprof", type=Path, help="override profiler from archived toolchain")
    p.add_argument("--trace-gemm", action="store_true", help="record GEMM dispatch choices in trace mode")
    p.add_argument("--timeout", type=int, help="seconds, default 150 short or 480 long, plus 10 s to stop")
    p.add_argument("--plan", action="store_true", help="print resolved run record only; do not create files or use the GPU")
    p.add_argument("--qsa-restore", type=Path, help="qsa8k: restore a session saved by qsa8k-prefix")
    a = p.parse_args()
    replay = a.case == "qsa8k"
    prefix = a.case == "qsa8k-prefix"
    if a.trace_gemm and a.mode != "trace":
        p.error("--trace-gemm requires --mode trace")
    if (replay or prefix) and a.mode != "normal":
        p.error("QSA replay collects numerical evidence; use normal mode")
    if a.qsa_restore and not replay:
        p.error("--qsa-restore requires qsa8k")
    if (replay or prefix) and a.engine == p.get_default("engine"):
        p.error("QSA replay requires a development executable")
    if a.mode == "timing" and a.case not in ("greedy8k", "draft8k", "long256k"):
        p.error("this case has no useful CLI stage timer; choose normal or trace")
    if a.engine != p.get_default("engine") and not a.source_commit:
        p.error("--engine requires --source-commit")
    source_commit = a.source_commit or BASE
    if a.timeout is not None and a.timeout <= 0:
        p.error("--timeout must be positive")
    out = a.out.resolve()
    engine = a.engine.resolve(strict=True)
    engine_hash = sha256(engine)
    if a.engine == p.get_default("engine") and (engine_hash != BASE_SHA256 or source_commit != BASE):
        p.error("archived executable does not match the recorded base identity")

    long = a.case == "long256k"
    fixed = a.case in ("fixed1", "fixed8")
    draft = a.case == "draft8k"
    timeout = a.timeout or (480 if long else 150)
    tokens = (REF / "strata-long.lPGHfokx/prompt-261888.tokens") if long else (HTTP / "paired/history-8192.tokens")
    token_count = 261888 if long else 8192
    expected = ("0e815103be0f374295a96e58e93d3b4bdf4e56838a77c18037cd9d99e7a81660" if long else
                "cc3ff902e93f3cc0b2d85147222006fee51606764e5bd69bcb11ab777ad303da")
    if replay or prefix:
        tokens = Path('/home/charl/.cache/workstation-inference/gfx906-20261209/calibration.tokens')
        expected = 'a3929c86aa280ccef2b815e0fc1eff313a7dc51e7969a66754cf23d89c91928a'
    prompt_ids = tokens.read_text().split()
    if sha256(tokens) != expected or len(prompt_ids) != token_count:
        p.error("prompt identity mismatch")
    config = MODEL / "strata/Abliterated-GSQ-RCO-IQ3_XXS"
    tune = REF / "strata-vertical-phase1.Mmx2CxTf/physical-pitch-v1.txt"
    files = {"--pack": config / "pack", "--native": config / "trunk.gguf",
             "--ple-gguf": MODEL / "source/GSQ-RCO-PLE-BF16/Qwen4-35B-A3B-ngram-BF16.gguf",
             "--expert-profile": config / "expert-profile.bin", "--rocblas-tuning": tune,
             "--tokens-file": tokens}
    if draft:
        files["--draft-model"] = MODEL / "strata/DFlash2/dflash2.pack"
        files["--draft-vocab"] = HTTP / "terminal/data/draft_vocab.bin"
    argv = [str(engine), "--max-context", "262144", "--kv-resident", "32768", "--vram-reserve-mib", "448",
            "--window-width", "8" if draft or replay or a.case == "fixed8" else "1"]
    for switch, path in files.items():
        argv.extend((switch, str(path.resolve(strict=True))))
    follow = prefix_text = restore_sha256 = None
    if prefix:
        token_count = 4093
        prefix_text = "\n".join(prompt_ids[:token_count]) + "\n"
        argv[argv.index("--tokens-file") + 1] = str(out / "prefix.tokens")
        argv += ["--logits-file", str(out / "logits.f32"), "--save-session", str(out / "prefix.session")]
    elif replay:
        seed = tokens.with_name('calibration-follow.tokens')
        ids = seed.read_text().split()
        if len(ids) != 256 or sha256(seed) != 'dd1d2e6f6ffdf4f1cbcbb8a3adc0daf9f901a5359ef92464719dff4f528f23b1':
            p.error("calibration continuation identity mismatch")
        follow = "\n".join(ids[:32]) + "\n"
        argv += ["--follow-file", str(out / "follow.tokens"), "--logits-file", str(out / "logits.f32"),
                 "--reject-first", "--state-fingerprint", "--trace-operators"]
        if a.qsa_restore:
            restore = a.qsa_restore.resolve(strict=True)
            argv += ["--restore-session", str(restore)]
            restore_sha256 = sha256(restore)
        else:
            argv += ["--qsa-fixture", str(out / "qsa"), "--qsa-fixture-layer", "3"]
    elif fixed:
        seed = HTTP / "paired/history-8192.follow"
        ids = seed.read_text().split()
        if len(ids) != 127 or sha256(seed) != "b4b084a13d85103caffdaee30b47bdda9bc2b31382f35239fdf63c0997989647":
            p.error("fixed continuation identity mismatch")
        # Both widths receive the same 128 IDs; T=8 has no ragged final Window.
        follow = "\n".join(ids + ids[:1]) + "\n"
        argv += ["--follow-file", str(out / "follow.tokens"), "--logits-file", "/dev/null"]
    else:
        argv += ["--max-new", "128" if a.case in ("greedy8k", "draft8k") else "1"]
    if draft:
        argv += ["--draft-conf", "0.55"]
    if a.mode != "normal":
        if long:
            argv += ["--kv-stats"]
        elif a.case in ("greedy8k", "draft8k"):
            argv += ["--decode-timing"]
    if a.trace_gemm:
        argv += ["--trace-gemm"]
    if a.mode == "trace":
        rocprof = a.rocprof
        if rocprof is None:
            line = next(s for s in (PRECISION / "toolchain.txt").read_text().splitlines()
                        if s.startswith("CMAKE_PREFIX_PATH:"))
            rocprof = Path(line.split("=", 1)[1]) / "bin/rocprofv3"
        argv = [str(rocprof.resolve(strict=True)), "--hip-runtime-trace", "--kernel-trace", "--memory-copy-trace",
                "--output-format", "csv", "-d", str(out / "trace"), "-o", "dispatch", "--", *argv]

    # No STRATA_, library override, preload, or profiler settings from the caller.
    env = {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"], "LC_ALL": "C"}
    argv = ["timeout", "--kill-after=10s", str(timeout), "numactl", "--cpunodebind=0", "--membind=0", *argv]
    record = {"case": a.case, "mode": a.mode, "source_commit": source_commit,
              "executable": str(engine), "executable_sha256": engine_hash, "argv": argv, "env": env,
              "prompt_tokens": token_count, "prompt_sha256": expected, "tuning_sha256": sha256(tune),
              "model_artifacts": {k: {"path": str(v), "bytes": v.stat().st_size, "mtime_ns": v.stat().st_mtime_ns}
                                  for k, v in files.items() if v.is_file()},
              "pack_index_sha256": sha256(files["--pack"] / "index.txt"),
              "follow_sha256": hashlib.sha256(follow.encode()).hexdigest() if follow else None,
              "prefix_sha256": hashlib.sha256(prefix_text.encode()).hexdigest() if prefix_text else None,
              "restore_sha256": restore_sha256,
              "draft_vocab_sha256": sha256(files["--draft-vocab"]) if draft else None,
              "gpu_bdf": GPU.name, "power_cap_watts": 125, "timeout_seconds": timeout}
    if a.plan:
        print(json.dumps(record, indent=2))
        return 0

    hw, = GPU.glob("hwmon/hwmon*")
    paths = {"vram_used_bytes": GPU / "mem_info_vram_used", "gpu_busy_pct": GPU / "gpu_busy_percent",
             "power_cap_uw": hw / "power1_cap", "power_uw": hw / "power1_input",
             "temp_millic": hw / "temp1_input", "sclk_hz": hw / "freq1_input", "mclk_hz": hw / "freq2_input"}
    # Use the same lock as the archived runs. Do not stop services or change the cap.
    with open("/tmp/mi50.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = subprocess.check_output(["systemctl", "show", "strata.service", "-p", "ActiveState", "--value"], text=True).strip()
        initial = sample(paths)
        vram = initial["vram_used_bytes"]
        if (state != "inactive" or initial["power_cap_uw"] != 125_000_000 or
                initial["gpu_busy_pct"] != 0 or vram is None or vram >= 100_000_000):
            p.error(f"expected inactive strata.service and idle MI50 at 125 W: {state}, {initial}")
        if shutil.disk_usage(out.parent).free < 4 * 1024**3:
            p.error("need 4 GiB free in the output filesystem")
        out.mkdir()
        if follow:
            (out / "follow.tokens").write_text(follow)
        if prefix_text:
            (out / "prefix.tokens").write_text(prefix_text)
        (out / "run.json").write_text(json.dumps({**record, "initial": initial}, indent=2) + "\n")
        start = time.monotonic()
        peak = vram
        count = 0
        cap_ok = True
        with (out / "engine.log").open("wb") as log, (out / "gpu.jsonl").open("w", buffering=1) as gpu:
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                while proc.poll() is None:
                    row = sample(paths)
                    gpu.write(json.dumps(row) + "\n")
                    peak = max(peak, row["vram_used_bytes"] or 0)
                    cap_ok &= row["power_cap_uw"] == 125_000_000
                    count += 1
                    time.sleep(0.15)
            finally:
                if proc.poll() is None:
                    # Keep the GPU lock until timeout has stopped its process group.
                    proc.terminate()
                exit_code = proc.wait()
        result = {"exit_code": exit_code, "wall_seconds": time.monotonic() - start,
                  "peak_sampled_vram_bytes": peak, "gpu_samples": count,
                  "all_sampled_caps_125w": cap_ok, "raw_log": "engine.log", "raw_samples": "gpu.jsonl"}
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result["exit_code"] or int(not cap_ok)


if __name__ == "__main__":
    sys.exit(main())
