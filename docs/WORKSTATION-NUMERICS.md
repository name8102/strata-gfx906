# Workstation numerical reference

For new development runs, see [the real GEMM fixture interface](workstation-results/compute-layer.md#configuration-and-replay). The archived flags below describe the original runs.

The reference is the deployed GSQ-RCO IQ3_XXS main shard and BF16 PLE shard, not the original BF16 model. Use the independent FP32 run for model comparisons and the saved FP64 replays for operator comparisons. A local replay that reuses Strata operands tests the operation; it does not test error propagated from earlier layers.

The Prefill Router retains FP32 accumulation and scores because quantizing the score before selection can change which experts run. Other projections can still use the faster FP16-output products. A V1 rocBLAS tuning row describes an FP16 output aliased onto a float row, so its physical half pitch is twice the stored pitch. Do not apply that solution to a compact FP16 output unless it was validated for that pitch.

Use the reference index under `hosts/workstation/llm-reference` in the NixOS configuration repository. The Workstation archive at `/data/llm-reference/gfx906-next.5KhBYpmt/` contains the exact commands, recorded flags, input token files, same-operand Router fixture, and `043f05566` results. The independent FP32 runs are under `/data/llm-reference/runs/`. Do not regenerate or overwrite the reference data. Run development tests at 125 W without using the production service.
