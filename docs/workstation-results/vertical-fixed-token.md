# Workstation fixed-token inference checkpoint

`strata-runtime` runs the full Qwen4 trunk in chunk order, then continues the same resident sequence with an eager T=1 Window. The prompt executor uses a loan from the expert-cache tail. It drains workspace readers and refills those slots before the Window uses its all-resident plan. GDN, INT8 QSA and PLE state belong to the sequence. The chunk and Window own their working memory separately; RoPE tables belong to the runtime. The legacy executable remains available for comparison.

The development test ran on the Workstation MI50 at 125 W with the GSQ-RCO IQ3_XXS model and BF16 PLE, using 33,024 resident INT8 cells. The PLE table was mapped and faulted in, but not locked by the login. No production service was used. The graph, DFlash2 and host KV paths are not part of this checkpoint.

## Numerics

The saved FP32 reference was not regenerated. For each comparison, Prefill processed the first 8,191 tokens, then the Window consumed the last prompt token and the fixed continuation. Each row below uses the same positions as the earlier candidate.

| Sequence | Logit rows | Previous native HIP mean / P99 KLD | New runtime mean / P99 KLD | First Window KLD |
| --- | ---: | ---: | ---: | ---: |
| Calibration | 256 | 0.06246 / 0.4120 | 0.06389 / 0.7178 | 0.02508 |
| Held-out prose | 128 | 0.01858 / 0.1017 | 0.01579 / 0.0622 | 0.0000971 |
| Held-out code and math | 128 | 0.01367 / 0.1063 | 0.01777 / 0.2124 | 0.0000416 |

The first Window chose the same top token as the FP32 reference on all three inputs. The calibration and code/math tails have not recovered to the earlier native HIP result. The executor split itself did not change the calibration logits (the complete dump matched bit for bit before and after the split).

The real-weight 257-token attention test compares an owned workspace with one borrowed from expert slots. It checks both migrated attention halves, the GDN recurrence and convolution history, and sampled resident KV storage. It reads back every expert slot after the loan. This is a storage and operator check, not a replacement for whole-model logit scoring. In this test the GDN QKV product must be compact, while the GDN gate and residual output use the physical FP16 pitch of an FP32 row. Reading a compact gate as pitched consumed old expert bytes and produced non-finite results before that distinction was restored.

## Fixed-input timing

| Workload | Tokens | Time | Rate |
| --- | ---: | ---: | ---: |
| Cold CLI Prefill, 8K | 8192 | 6.58431 s | 1244.17 tok/s |
| Cold CLI Prefill, 32K | 32768 | 25.5403 s | 1282.99 tok/s |
| Eager T=1 calibration continuation | 257 | 4.23153 s | 60.7346 tok/s |

Prefill timing excludes model load but includes sequence setup, workspace loan/refill and the final head. The archived CLI Prefill controls time the batched path separately from refill and the Window; retain that distinction when comparing the two. Eager T=1 timing includes the first Window setup, but excludes output file writes. It is not comparable to DFlash2 generation throughput. See the [raw log excerpts and logits hashes](vertical-fixed-token-runs.txt).

## Reproduction

The build, commands and raw results are saved in `/data/llm-reference/strata-vertical-runtime.FbaDo1VZ/`. `verify-native-prefill.sh` runs the 8K and 32K fixed inputs, `verify-native-window-matched.sh` takes a fixed continuation, and `verify-chunk-attention.sh` runs the expert-loan check. `score-window.py` checks the token sequence against the saved reference before scoring. The new application writes one raw FP32 vocabulary row for the last prompt token and one row for every token from `--follow-file`.
