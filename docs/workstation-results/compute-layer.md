# Workstation compute layer

## Configuration and replay

Use the `strata` development executable with the Workstation model, PLE table, expert profile and draft artifacts. Set the logical and resident K/V capacities with `--max-context 262144 --kv-resident 32768`. The Q4_0 draft head is selected by `--draft-vocab`, not an environment flag. Use `--rocblas-tuning PATH` to load the tuning file, or a directory that contains the table for the installed rocBLAS version. Omit the option to use library defaults. A specified table that does not match the device or library version is an initialization error.

The tested compute choices are no longer settings in the Workstation launch environment. In particular, Prefill binds the FP32 Router, gfx906 tiled QSA scorer and GDN WY with its short-chunk fallback. Dense projections use the dequantization side stream and select compact or pitched output from the consumer layout. Native quantized paths still check actual shape and weight format. Window keeps its size-specific kernels and binds the device Router plan. The old `STRATA_SELECT_LONG*`, `STRATA_VERIFY_DEVICE_PLAN`, `STRATA_KV_HOST_DMA` and `STRATA_DF2_HEAD_Q4` entries in the pre-cutover configuration did not select a path in `baddea657`.

For a real GEMM fixture, add `--gemm-fixture PREFIX --gemm-fixture-shape T,N,K,LDC[,L]`. Give `LDC` in output elements, not bytes or the elements of an aliased view. Optional `L` is the zero-based layer. Repeat the pair for distinct products in the same run. Each selector records the first matching product outside Graph capture, before widening or reusing the output. Its JSON metadata names the layer, actual operand and output types, accumulation type, strides and accepted library implementation. Pass the metadata's dimensions, mode and solution to `replay_rocblas`, with the saved `.x.f16` and `.w.f16` files. The `.y` file contains only the logical output rows. `--trace-gemm`, `--kv-stats`, `--decode-timing` and the HTTP `--dump-first-logits PREFIX` switch are separate diagnostics. Do not use fixture or trace runs to measure ordinary throughput.

## Control

The new test archive is `/data/llm-reference/strata-compute.OqpneAYR/`. It contains the control and development binaries, build settings, exact argument and environment records, raw logits, generated IDs and GPU telemetry. The control binary is the archived cutover build (`e7d518e21859c3a39feecf16a8e93d333c45663aa48178bf1978347f2319728e`). The clean `baddea657` rebuild has the same host text and read-only data and the same executable sections in its embedded GPU code objects. The archived build's extra `hit_hook.hpp` include declares only an unused type. The source comparison and binary checks distinguish this control from the earlier `043f05566` FP32 Router reference.

Both CLI arms use the same MI50 at 125 W, ROCm 7.14, rocBLAS `5.5.0.cd957402309`, GSQ-RCO IQ3_XXS weights, BF16 PLE, INT8 K/V, an 8,192-row Prefill limit and 10,240 resident experts. They use the inputs in [the paired Decode record](paired-decode.md), not new tokenization of the HTTP prompts. The control takes the archived launch environment. The development executable takes the same table via CLI with no `STRATA_*` settings. No production package or service was changed.

## Measured results

The development executable is `5f3ec5561ae6800b089ad561726ebb4c6fe63fc024ad2a02e79933a321dc68f7` (SHA-256). CTest passed all 16 registered tests, including FP32 Router output, both accumulator types for sliced FP16 output, side-stream dequantization, GDN WY, device routing, INT8 KV DMA, and conversation state. Invalid fixture arguments failed before model load.

All six 8K and 32K FP32 logit files (fixed T=1, fixed T=8, and a T=1–8 cycle at each length) match the control byte for byte. At each length, the development build reports the same effective state hash across the three width schedules. The 128 greedy IDs after the 8K input also match the control.

| CLI metric | Control | Development |
| --- | ---: | ---: |
| 8K cold Prefill including final head and setup, s; median (range), three runs | 9.31 (8.74–9.48) | 9.02 (8.97–9.03) |
| 32K cold Prefill including final head and setup, s; median (range), three runs | 27.85 (27.38–28.73) | 27.73 (27.67–28.32) |
| 8K cycle T=1 / T=8 steady mean, ms | 16.92 / 45.48 | 16.64 / 45.11 |
| 32K cycle T=1 / T=8 steady mean, ms | 16.87 / 51.40 | 16.97 / 44.73 |
| 8K greedy Decode, tok/s | 60.88 | 57.33 |
| Highest sampled VRAM in completed 8K/32K cases, GiB | 15.06 | 15.03 |

The cycle timing includes logit transfer and accepted commit, excludes the first round at each width, and has only two to four timed rounds per width. In the separate fixed-T=1 runs, total time for 127 steps increased from 2.24 to 2.38 s at 8K and from 2.24 to 2.37 s at 32K. Those measurements include the first call. The slower 8K greedy result is one sample per build; the cycle does not show the same change in steady T=1. The measurements do not establish a cause or rule out a Decode regression. VRAM values are sampled high-water marks, not allocator totals.

Validation stopped after the 32K cycle. The archive contains 256K greedy and Q4_0 DFlash2 controls, but no matching development results. Partial-prefix commit and real GEMM capture were not rerun on the model. HTTP, RAM/SSD recovery and vision were not repeated on this build. These results do not replace the cutover acceptance for those paths.

Excluding tests and benchmarks, the engine diff adds 567 lines and removes 2,362 (file moves counted as changes within the moved files). The linked binary contains 164 distinct standalone `STRATA_*` strings, down from 216. This is a binary string count, not a count of settings that can change an actual inference run. Legacy kernel and resource switches remain outside the converged launch configuration. At `8dec341ac`, the GEMM views did not yet replace the raw activation, expert and KV interfaces across Window, and the fixture interface did not capture those operations.

## Compute-layer refactor II

Prefill and Window now borrow weight and activation views. A weight view identifies its GGUF format and its storage separately. A split Q8_0 image stores the same codes and scales in two planes. The native loader still uses an in-place split or a second copy at the same shapes as before; it does not reformat weights at dispatch. Window MMVQ uses the bound layout. Prefill's existing dequantizer uses the packed-weight registration made by the loader. GEMM still uses the original dequantization slots, streams, shape selection and rocBLAS table.

The routed expert operator takes an ordered batch of blob pointers, group bounds, source token rows and destination rows. Prefill owns grouping, record publication and staging. Window owns the resident device plan and writes rows in token/rank order. The kernels retain their sparse Q8_1 and tiled FP32-scale INT8 paths. For IQ Down, the tiled path uses H15 (`254*hi + lo`) for the SwiGLU result. The two executors retain their original quantizers and reduction order. No new device storage, transfers or synchronization are required in ordinary inference.

Use `--trace-operators` to see the weight format and layout, activation encoding, arithmetic and selected dispatch. Prefill reports the group sizes; Window reports the device-plan shape during graph capture, not the route IDs chosen by a replay. This is a host dispatch trace, not an expert tensor dump. To replay a routed call, a diagnostic consumer must supply the original encoded activation rows, expert blobs in group order, and the group bounds and token/destination maps to the same borrowed batch interface. The tests use synthetic operands for this path. The real fixture format remains the GEMM format above.

The change removes the `strata_pf_own` library, its unused prompt kernel families and obsolete dispatch strategies. Engine source and build definitions are about 21,000 lines smaller, excluding tests and probes. The `STRATA_*` binary-string count is 112, against 164 at `8dec341ac` and 216 at `baddea657`. This count includes diagnostic and other retained strings. The Workstation projection and routed expert policies no longer read the removed strategy switches. The CLI still accepts the rocBLAS table and explicit diagnostics; resource, QSA, GDN and drafter settings outside this change were not consolidated.

### Validation records

See [the refactor II test records](compute-layer-ii/). `control-*` uses `8dec341ac`; `base-*` uses `baddea657`. The run JSON records the command, environment overrides and executable hash. The operator log uses synthetic data. The fixture metadata and replay output come from the real 8K prompt.

The complete archive is `/data/llm-reference/strata-quant.nHRf5W/` on Workstation. It also contains the FP32 logits, binary GEMM operands and outputs, and the full operator trace. The runs used the same gfx906 toolchain as the direct control, the same model and input artifacts, the same rocBLAS tuning file, and the same 125 W cap. The production service was not started.

## Model and Window numerical boundaries

Prefill and small Windows keep different algorithms. In particular, the GDN WY scan rounds temporary state and delta operands to FP16 for packed products, while the small-window recurrence keeps its FP32 state and reduction order. Sharing a kernel between them would change the numerical contract. The same constraint applies to the tiled prompt scorer, the small-window scorer and their exact FP32 tail. Operator traces now identify these paths and the consumer's physical pitch, rather than treating all intermediates as compact FP32 rows.

Accepted-prefix commit retains recurrence inputs, not a full recurrent-state image for each proposal. The state-only recurrence in commit is therefore required work, not a second output calculation. QSA replays accepted raw index keys into the mutable tail. Rejected K/V bytes can remain outside the visible prefix. PLE commits the normalized history after the last accepted row; zero acceptance publishes no state. A replay fixture must include the pre-window committed state, weights, raw and convolved GDN rows, gates, raw index keys, positions and accepted count. Unused workspace bytes and rejected K/V bytes are not a valid-state oracle. The existing trace is still a dispatch description, not a complete real-tensor capture facility.

DFlash2 keeps the archived Workstation build's effective joined two-stream graph and stream priority. The old `STRATA_USE_HIP` conditional was not defined on this source in that build, so changing it to the old comment's single-stream HIP default would be a policy change. Draft acceptance, confidence and the eight-row target Window are unchanged. No new precision policy is introduced for the full-vocabulary or Q4_0 subset head.

The model/Window experiment records start at [model-window/summary.json](model-window/summary.json). They separate operator checks, fixed-token valid-state checks and paired performance measurements. The owner stopped the performance run and requested a commit before the planned paired repetitions finished; these records do not establish performance acceptance. Raw tensor files and full timing traces remain in the archive named by the JSON records. Resource ownership, KV placement, pinned buffers and global resource settings remain separate work.
