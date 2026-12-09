# Workstation engine cutover

`engine` now builds one HIP gfx906 inference executable, `strata`. CLI fixed-token runs and the Python service both use the same runtime. The separate CPU `strata-vision` reader is still used for Qwen4 images; it is not part of the inference executable. The production package and system service were not changed.

The main entry, split and standalone inference engines, old Prefill assembly and Verifier, MTP, remote and peer experts, and routed CPU expert execution were removed from this branch. The active target keeps GGUF and packed expert layout readers, storage and transfer code, the snapshot codec, the quantizers, and the shared GPU kernels. In particular, host expert backing and layout validation do not execute experts on the CPU. The snapshot codec borrows `SequenceState` and accepts only persistent buffers; it no longer depends on the former `SessionState` execution arena.

The archived `043f05566` control binary and exact replay arguments remain at the locations in [the paired Decode results](paired-decode.md). The development vision and HTTP results, including the numerical comparison limit, are in [the HTTP record](http-runtime.md).

## Post-cutover checks

The clean build and regression archive is `/data/llm-reference/strata-cleanup.WFt5krw4/`. The default build and Workstation test targets built. The executable's symbol list had no legacy main, Verifier, MTP, remote/peer expert, file-backed engine dispatcher, or CPU expert pool symbols. The linked GPU libraries are the Workstation HIP runtime, rocBLAS and hipBLAS (hipBLASLt is a transitive dependency). The conversation file, conversation cache and Window rule tests passed.

The cleaned executable matched the pre-cutover FP32 logit files and effective state hashes byte for byte for the 8,192- and 32,768-ID fixed-token runs. The T=1 steady means were 16.56/16.68 ms after cleanup and 16.56/16.90 ms before cleanup. The T=8 means were 44.96/45.02 ms after cleanup and 45.47/45.25 ms before cleanup. These are small fixed-window samples with logit transfer, not model Decode rates. Cold Prefill with final head and sequence setup took 10.06/27.80 s after cleanup versus 9.68/26.49 s before cleanup; these single runs do not resolve a repeatable Prefill difference.

The cleaned service repeated the single-image and multi-image OCR, chart answer, changed-image miss, text-after-image, RAM retry, and SSD restart tests. Greedy and DFlash2 gave the same OCR answers. The maximum sample during the vision test was 15.412 GiB, including startup; the engine reported 10,240 resident experts. The identical-input vision fixture's independent CPU encode measured 310 ms.

## Source change

Compared with `043f05566`, the engine source, include and build trees (including the removed Metal, SYCL and Spark trees), and `terminal/serve/server.py`, gained 5,669 and lost 626,056 lines after excluding docs, fixtures, and clearly named test, probe, parity, oracle and benchmark files. Of the losses, 616,666 lines were in files removed entirely. Most of the count is standalone model/backend source, not code that ran on Workstation. The former main, Prefill and Verifier files alone were 25,161, 8,824 and 7,054 lines at `be5a78441`. The new application, runtime, executors, Qwen4 model and state directories add 4,719 lines relative to `043f05566`. The remaining additions and edits are principally changes to retained shared code, the build, and the HTTP bridge. These are source counts, not linked instruction or memory counts.
