# Workstation runtime assembly check

Build `strata-runtime` with the native HIP configuration (`STRATA_BACKEND=hip`, `CMAKE_HIP_ARCHITECTURES=gfx906`). This development target has its own application entry. The existing `strata` target is unchanged and remains a control during the migration.

The check used the real GSQ-RCO IQ3_XXS model and BF16 PLE on the Workstation MI50 at 125 W. It bound all model layers, read one real embedding through the native GPU gather, filled the expert cache from the pinned GGUF-backed arena with queued copies, and read back one slot. The PLE table was mapped and faulted in, but the login could not lock it in RAM. The sequence size in the output is a budget, not an allocated or verified session.

```text
Loaded Qwen4 on AMD Radeon Pro VII: 40 bound layers, 2476732928 device weight bytes, 160003584 PLE table rows, 10240/10240 resident experts
Planned INT8 sequence storage: 33024 cells, 465982976 bytes
```

The target rejected `--mtp`. Its linked symbol list contained no `engine_main`, `Verifier`, DFlash2 or MTP drafter, remote/peer expert runtime, or routed CPU expert pool `run` methods. The shared host source readers and GPU kernels still supply the low-level code. This check does not run Prefill or Decode.

The command, build records, symbol list, and raw log are in `/data/llm-reference/strata-vertical-runtime.FbaDo1VZ/` on the Workstation. Run `bash verify-assembly.sh` there to repeat the check. It requires an idle GPU and does not use the production service.
