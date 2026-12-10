# Workstation numerical reference

For new development runs, see [the real GEMM fixture interface](workstation-results/compute-layer.md#configuration-and-replay). The archived flags below describe the original runs.

The reference is the GSQ-RCO IQ3_XXS main shard and BF16 PLE shard used for deployment, not the original BF16 model. Use the independent FP32 run for model comparisons and the saved FP64 replays for operator comparisons. A local replay that reuses Strata operands tests the operation; it does not test error propagated from earlier layers. Count additional representation changes made by the engine, such as converting BF16 QSA K/V projection weights to Q8_0, on the candidate side of this comparison. This weight conversion is separate from INT8 storage of the projected K/V rows.

The Prefill Router retains FP32 accumulation and scores because quantizing the score before selection can change which experts run. Other projections can still use the faster FP16-output products. A V1 rocBLAS tuning row describes an FP16 output aliased onto a float row, so its physical half pitch is twice the stored pitch. Do not apply that solution to a compact FP16 output unless it was validated for that pitch.

Use the reference index under `hosts/workstation/llm-reference` in the NixOS configuration repository. The Workstation archive at `/data/llm-reference/gfx906-next.5KhBYpmt/` contains the exact commands, recorded flags, input token files, same-operand Router fixture, and `043f05566` results. The independent FP32 runs are under `/data/llm-reference/runs/`. Do not regenerate or overwrite the reference data. Run development tests at 125 W without using the production service.

## Precision priorities

The [model record](workstation-results/precision-i/model.json) has the calibration and two held-out baselines, a Prefill boundary comparison, and the scoped GDN QKV prototype. The [operator record](workstation-results/precision-i/operators.json) has the real GEMM, HC, MoE, QSA, and WY replays.

1. **Keep FP32 accumulation for compact Prefill GDN QKV in development.** It retains the FP16 operands and output and the physical pitch. The [dense record](workstation-results/precision-i/dense.json) shows better mean and tail KLD on all three full-Prefill inputs, but more high-margin top-token changes on calibration and a worse continuation tail when the last prompt token moves into a T=1 Window. Uniform FP32 with the archived table makes Prefill slower, with mixed accuracy changes. With the candidate table, the runtime accepted nearly all the pitched output and HC Down solution requests, but their replay gains did not carry over to an appreciable Prefill gain. Accuracy was still mixed on calibration. Keep the archived table and physical pitches; do not promote the uniform policy or select new solutions.
2. **Check whether preserving the source K/V projection weights is worthwhile before changing KV storage.** The loader adds a second quantization even though the source tensors are BF16. The local replay separates this from INT8 KV and scorer error. Check the allocation and Window dispatch cost before a model trial. The QSA scorer can change the selection at narrow boundaries, but at the sampled layer its effect on attention was smaller than that of INT8 KV. Also account for the cell-based selection budget: it can keep part of one extra ranked block beyond the whole-block reference budget.
3. **Keep H15 and WY.** On the sampled MoE layer, input quantization dominates the fused arithmetic and Down error. A same-size Q8x16 input representation reduced local error, but it needs separate scale handling in the DOT4 kernel and has no demonstrated whole-model benefit on this build. WY on short real inputs showed no unstable state growth. Do not infer long-state parity from that result.

Keep the Prefill indexer on the FP16 dot2 scorer. Signed INT8 dot4 can enclose the FP16 scores on the sampled rows, but exact correction touches every sampled key tile. A narrow fixed band misses selected cells. The [scorer replay](workstation-results/qsa-score-screen.json) records the costs and the difference between same-input errors and historical long-run drift. The long archive has selected IDs and logits, not the indexer operands or scores. If long score distributions are needed, attach the last-chunk fixture to a planned run with a nonrepeated input. The [FP16 prepack probe](workstation-results/qsa-score-prepack.json) favors the original tile without prefetch. Prefill uses prepacked operands when the query and its completed keys fit in the unused part of the MoE workspace. It keeps the original scorer when the selection is an identity or the operands do not fit. This does not replace the persistent FP32 indexer or change session files. The real 8K cold replay and a continuation from the same restored FP32 prefix agreed bit for bit on the checked outputs. The single cold 256K timing pair does not establish a repeatable throughput gain; validate the combined candidate at the integration checkpoint.

The last prompt token changes both the Prefill product shape and the initial states seen by the continuation. Its scheduling experiment shows why a sequence of Decode errors cannot be counted as error introduced by Decode alone. Same-input Router scoring retained its expert set, yet the independent model selected a different expert on one sampled row. The remaining continuation tail is not assigned to individual layers, KV, or recurrent state.

## Workstation QSA Prefill attention

The development candidate uses online attention for the fixed gfx906 GQA8 geometry. It consumes the original selected IDs, causal width, and paged INT8 KV, not a new selection or state format. Each wave uses its own running maximum and FP32 accumulators, then merges the wave states on a common maximum. This schedule avoids preserving scores or probabilities in global scratch. It rounds probabilities to FP16 against the running maximum rather than the final maximum, so matching inputs do not imply bit-identical outputs to the former packed path.

The [QSA attention record](workstation-results/qsa-online.json) gives the experimental commits and the same-selection, trace, generation, and held-out comparisons. Use those commits to reproduce the packed and experimental controls; this build has only the online Prefill path. The real attention and prompt phases became faster, but the greedy continuation followed a different trajectory with more DFlash2 verification rounds and no request-time gain on the short workload. Check the complete request and held-out quality in the combined candidate. Neither the short trace nor that generation pair establishes a longer-context gain. Window attention, snapshots, and the INT8 KV representation are unchanged.

## Dense accumulation and tuning checks

Use `terminal/tools/hip/build_workstation_dense.sh BUILD CACHE` on a clean checkout of the development commit. `BUILD` must be a new directory; `CACHE` can be `/data/llm-reference/strata-resources.gVyLbINw/build/CMakeCache.txt` on Workstation. The CPU-only build saves separate scoped and uniform Prefill executables, the source patch for the uniform candidate, and executable hashes. It does not run GPU tests.

Use a Python with NumPy. Before running the commands below, confirm the card is idle. The runner takes the MI50 lock and checks the 125 W cap and the inactive production service. `OUT` must be a new test archive outside the saved reference and Stage I directories. Read the references in place.

```sh
mkdir "$OUT"
dense=terminal/tools/hip/workstation_dense.py
stage_i=/data/llm-reference/strata-precision-i.P6RnIAwo
control=/data/llm-reference/strata-resources.gVyLbINw/build/strata

python3 "$dense" tune "$BUILD/build/tune_rocblas" "$OUT/tune"
python3 "$dense" replay "$BUILD/build/replay_rocblas" "$OUT/replay" \
    "$stage_i/gdn-qkv" "$stage_i/attention-out" "$stage_i/hc-down" \
    --table "$OUT/tune/candidate.v2"
python3 "$dense" model "$BUILD/strata-qkv-f32" "$OUT/scoped" --control "$control"
python3 "$dense" model "$BUILD/strata-uniform-f32" "$OUT/uniform" --control "$BUILD/strata-qkv-f32"
```

The tuning pass first uses synthetic operands at the recorded physical pitches. Add `--shapes` for other long dense projections (see `tune --help`), or use `fixture` to capture real operands and a dispatch trace when a saved fixture is not available. The V2 candidate table retains the original FP16-compute rows with their physical pitches, and limits new FP32-compute solutions to measured token widths. These selections are provisional. Replay the candidate and archived solutions at the exact compute type, output type and pitch. For HC Down, compare GEMM **plus** full widening: pitched output widens in place, while compact output needs a separate float image. A faster compact GEMM alone is not evidence that the full model will be faster or retain the same number of resident experts.

First run the model arms with the same archived tuning table. Then compare the **same uniform executable** with the archived and candidate tables to test the new FP32-compute solutions. The scoped executable still issues GDN/QSA output and HC Down with FP16 accumulation, so merely loading the candidate table there does not test these solutions. `model` scores all three independent FP32 references and adds calibration T=8 and a split run with the last prompt token in T=1 Window. The split run discards the extra prediction after the shortened Prefill so all scored rows refer to identical token positions. Report fixed-token Window rate separately from generation throughput. Use `--trace --cases calibration --schedules w1` in a separate run to confirm the actual solution and inspect sampled expert routes; do not use diagnostic timing to select a policy. The archive records raw logs, row-level errors, sampled VRAM, and expert residency. Neither operator replay nor calibration alone is a model-acceptance result.
