# Workstation Window, Graph and DFlash2 results

Workstation MI50 at 125 W, ROCm 7.14, rocBLAS `5.5.0.cd957402309`. The Qwen4-35B-A3B GSQ-RCO IQ3_XXS target used BF16 PLE, all 10,240 experts in VRAM, and 33,024 resident INT8 cells. Tests used a separate `strata-runtime` executable. The production package and service were not used.

## Numerical and state checks

- After the 8,191-token calibration Prefill, eager widths 1, 2, 4 and 8 and their HIP Graph replays produced identical FP32 logits for the same 257-token continuation. The complete dumps also matched the previous T=1 checkpoint byte for byte.
- An eight-row proposal rejected in full left the effective state hash unchanged. Replaying eight-row proposals with a maximum of three rows committed per round then produced the same committed logits and final state as T=1, both in eager mode and with Graph replay. The checks include GDN recurrence and convolution history, PLE history and preceding tokens, committed token history, visible QSA KV/scales, and active Indexer data. They exclude the uncommitted KV and Indexer scratch range and inactive slots.
- Both held-out continuations (prose and code/math, 129 fixed rows each) also matched the saved T=1 dumps byte for byte with T=8 Graph replay.
- The saved independent FP32 reference scored 256 calibration rows: mean KLD `0.0638850313`, P99 `0.7178303583`, first row `0.0250816134`, top-1 agreement `187/256`. The reference was not regenerated. The new batching and replay did not change the prior calibration result.

## Generation

The CLI consumed the archived 8K and 32K token prompts and chose 128 new tokens without a fixed continuation. DFlash2 used the installed Qwen4 draft pack with block-input taps, the full target head, a maximum of seven proposals per round, and confidence `0.55`. Within each prompt, ordinary greedy and DFlash2 generation returned the same token IDs and final effective state hash.

| Prompt | New greedy (tok/s) | New DFlash2 (tok/s) | New accepted / proposed | `043f05566` DFlash2 (tok/s) | Control accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 60.92 | 72.03 | 67/96 (69.8%) | 65.77 | 60/81 (74.1%) |
| 32,768 | 59.30 | 68.44 | 65/103 (63.1%) | 57.43 | 55/82 (67.1%) |

Sampled peak VRAM was 14.47/14.52 GiB for ordinary greedy generation and 14.85/14.90 GiB with DFlash2 (8K/32K). The samples include model load and Prefill and use the GPU's `mem_info_vram_used` counter at 150 ms intervals.

The control uses the FP32 Prefill Router, the same prompt IDs, maximum output length, resident capacity, draft pack and full-head confidence settings. It uses its own Prefill, taps and verify path, so it chooses a different continuation. The measured rates are end-to-end decode observations, not a same-token measurement of target-window cost. The new decode timer starts after the first target pick, includes the draft and the commits of the generated tokens, and excludes model load, prompt processing and the state check. These are single runs on each input, not a throughput range across workloads.

## Fixed-token cost

Rates include host staging, the first capture of each used width, output logits transfer and state commit. They exclude Prefill, logit file writes and the state check. The last window can be narrower than the selected width.

| Prefill tokens | Fixed tokens | Width | Eager (tok/s) | Graph (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 8,191 | 257 | 1 | 60.94 | 60.26 |
| 8,191 | 257 | 2 | 99.69 | 99.66 |
| 8,191 | 257 | 4 | 142.01 | 139.98 |
| 8,191 | 257 | 8 | 172.62 | 170.15 |
| 32,768 | 256 | 1 | 59.14 | 59.07 |
| 32,768 | 256 | 8 | 171.28 | 169.67 |

The 32K runs filled all 33,024 cells. T=1 and T=8 had byte-identical logits and equal final effective state hashes in both modes. Peak sampled VRAM in the fixed runs was 14.48 GiB at 8K and 14.53 GiB at 32K.

For the legacy Graph comparison, `043f05566` used the same fixed IDs with the first fixed token as its prompt handoff and an oracle for the subsequent proposals. It reported 173.49 and 173.19 fixed tok/s at 8K and 32K. These rates are close to 170.15 and 169.67 tok/s in the new Graph; the legacy timer does not use the same logits readback and final-commit boundaries. The legacy steady T=8 rounds were 41.06 and 41.84 ms, respectively. Do not read the fixed-token rates as free-generation throughput.

## Handoff

[Raw excerpts](vertical-window-runs.txt) and the full logs, scripts, sampled VRAM and logit files under `/data/llm-reference/strata-window.D4U1gvIS/` record these runs. `run.sh` invokes only the development executable. `gen.sh`, `fixed32.sh`, `control.py` and `score.py` reproduce the generation, fixed 32K windows, control and FP32 score, respectively. `nm` found no legacy Verifier, MTP drafter, or multi-GPU executor in `strata-runtime`.

Graph replay removes per-operator host dispatch, but did not improve wall time in these fixed-token runs that include first capture. This is the all-resident checkpoint only. Use these fixed-token and accepted-prefix checks when adding host KV and long-context graph bindings; the measurements do not cover those paths.
