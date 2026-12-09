# Same-input Workstation Decode control

## Inputs and settings

The Workstation archive `/data/llm-reference/strata-http.AM67IYet/paired/` holds the replay arguments, logs, and token files. The historical slot files under `/data/strata-bench/slots-20261209/` contain the actual committed token stream: the original input followed by 127 committed output IDs for a 128-token output budget. The benchmarks use the leading IDs below, without re-tokenizing or re-rendering the template. The slot files do not supply the original HTTP request body or all runtime parameters. Do not use the later repeated 32K text from the vertical runtime archive as a substitute for these inputs.

| Prompt IDs | SHA-256 (packed little-endian int32 IDs) |
| ---: | --- |
| 8,192 | `1ee5bb131238d5e8e840b7dd6c6ae7d8cd95d2fcfcd9d60218ee558a352a5ad2` |
| 32,768 | `c2a7188603977746572bc776e80e851a87d24f2796cf31da95469e2b3a5ab5be` |
| 261,888 | `48596e98272192b693e5036bf1962882531141b6f7a5fc92beb04eed85857130` |

The control is `043f05566` with the FP32 Prefill Router (`strata-control`, SHA-256 `68593bbcc6e4054494b930134573f1c3426c7bba1f37bb2bfc2d63744412846e`). The full-head comparison uses the same IQ3_XXS target, BF16 PLE, DFlash2 pack, block-input taps, full native head, 0.55 draft confidence, maximum width 8, no lookup proposals, and greedy sampling. Both builds use a cold sequence, one MI50 at 125 W, ROCm 7.14 and rocBLAS `5.5.0.cd957402309`, 8192 maximum Prefill chunk, 32,768 resident INT8 K/V cells and 262,144 logical cells. Each run requests and emits 128 tokens. The new full-head executable SHA-256 is `fb0acf7b5d1cc6f5233ef6bbe0446a3f73b91a32acabc1fdbed14e5da63c68f0`.

## Full-head free generation

| Input IDs | Control greedy tok/s | New greedy tok/s | Control DFlash2 tok/s (accepted / proposed) | New DFlash2 tok/s (accepted / proposed) |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 63.84 | 61.10 | 68.63 (60 / 75) | 75.02 (67 / 87) |
| 32,768 | 63.16 | 60.28 | 64.97 (65 / 98) | 75.37 (67 / 83) |
| 261,888 | 58.27 | 56.43 | 57.46 (58 / 83) | 67.48 (62 / 80) |

At 261,888 input IDs the control emitted 1.83 tokens per round (128 in 70 rounds), and the new runtime emitted 1.94 (128 in 66 rounds). Their reported Decode elapsed times were 2,227.7 ms and 1,897.0 ms. The legacy timer includes the first pick differently and the new timer includes final commit and draft-context update. The control's prompt-only timer reported 212.826 s for 261,887 rows, with first pick at 213.538 s. The new runtime reported 213.763 s through its first pick, including lazy sequence and Graph setup. These are cold CLI results, not HTTP TTFT measurements. The new run had all 10,240 experts resident for Decode. Peak sampled VRAM was 15.38 GiB for the control and 15.40 GiB for the new run.

The new long run used widths 1–8 with counts `25,21,9,7,2,1,0,1`. The mean host-side round cost was 28.71 ms. By width, mean Draft / Verify / Commit cost in ms was `5.75/17.69/0.00`, `5.98/21.09/0.49`, `5.93/25.61/0.55`, `6.50/29.64/0.68`, `6.08/33.10/0.67`, `5.89/36.97/0.94`, no T=7 sample, and `5.04/54.08/1.19`. The T=1 step commits in the verify graph. The small samples at the wide end include first-use costs. Window scope counted 109,494 selected-page misses in 754,870 lookups and 462,502,656 logical miss-fill bytes. This is not a PCIe transfer counter or a separate measurement of miss wait. The per-round logs and GPU telemetry are kept in the archive.

The full-head runs did not reproduce the historical production figure of about 90 tok/s on either runtime. The new engine did not lose proposal efficiency on this particular fixed input and configuration; the target models can still select different continuations, so this does not isolate an arithmetic cause. A separate difference is visible in the production start record: it used the 106,299-row Q4_0 draft head and lookup chaining, not full-head, lookup-off drafting. Do not compare the original production rate with a full-head diagnostic as if it varied only the target executor. With the production vocabulary, Q4_0 draft head, and `--lookup-chain 2`, the FP32 Router control emitted 128 tokens in 2,018.8 ms (63.40 tok/s) on the 261,888-ID input. This changes two settings together and is still not a replay of the original production HTTP timing. The new runtime with the same Q4_0 vocabulary but no lookup chaining emitted 128 tokens in 1,724.5 ms (74.22 tok/s), accepting 59 of 83 proposals in 69 rounds. The Q4_0 head improved the new runtime's long Decode rate over its own full-head run even though accepted proposals fell. On this input it recovered time per round, not the historical count of committed tokens per round.

A Workstation runtime that uses the Q4_0 draft subset can restore a full-head session from the same target and drafter. The subset changes only speculative proposals. The session stores target state and draft K/V derived from committed target taps, not the proposed IDs or draft-head logits. The compatibility check still requires the same draft weights and tap style, target identity, configuration, and valid payload. Subset saves retain their vocabulary identity; the reverse restore is not enabled. Matching state formats does not imply matching proposals or acceptance rates. The [same-snapshot comparison](dflash2-head-pair.json) uses the non-repeated long input above. It isolates the Decode gain from Prefill and SSD restore and checks the generated IDs.

## Fixed input and width

The `fixed` archive cycles widths 1–8 over the stored continuation IDs, repeating the last stored ID to make a 128-row input to the fixed-token harness. Each width excludes its first timed round, leaving two to four measurements per width. The 261,888-token input gave these host-side means in ms:

| Engine / included work | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=7 | T=8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control, forced continuation and oracle proposals | 16.99 | 19.32 | 23.63 | 27.93 | 31.89 | 36.41 | 41.78 | 45.42 |
| New fixed-logit runner | 17.84 | 21.11 | 25.89 | 30.84 | 34.13 | 38.88 | 44.69 | 48.34 |

The old probe starts with its last prompt token and writes picks; the new probe copies full FP32 logits to the host and includes the explicit commit. The costs establish the size of a remaining difference under the recorded probes, not a kernel-only regression. The new Q4_0 exact-prefix check in the same archive reused all 8,320 IDs without a new prompt token. Live and SSD recovery agreed on continuation IDs, effective target state, saved draft context and proposal counts.
