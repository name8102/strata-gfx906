# Workstation long context and recovery

Tests use the development `strata-runtime` on one MI50 at 125 W, ROCm 7.14 and rocBLAS `5.5.0.cd957402309`. The target is the installed Qwen4-35B-A3B GSQ-RCO IQ3_XXS model with BF16 PLE and INT8 KV. The long runs use `--max-context 262144 --kv-resident 32768`, with all 10,240 experts resident before generation. The production service stayed inactive.

## Evidence and workloads

The Workstation archive is `/data/llm-reference/strata-long.lPGHfokx/`. It holds the scripts, logit files, exact token files, snapshot files, run logs and sampled VRAM. The [run excerpts](vertical-long-runs.txt) include the input, logit and executable hashes. `run.sh` checks the power cap, the service and idle VRAM before each run. `bench-long.sh` records the long test arguments. The archive keeps `runtime-host-kv-checkpoint`, `build/strata-runtime` (tiled-scorer benchmark) and `final-bin/strata-runtime` (final checks) separate. The 64K, 128K and 261,888-token inputs repeat the archived 32K fixed-token prompt; they test real model execution and long state, not the same conversation as the historical `043f05566` workload. The fixed continuations are archived token IDs. No independent FP32 reference was regenerated.

At this capacity, the persistent layout reserves 752,026,112 device bytes (including GDN, PLE and Indexer) and 2,768,240,640 pinned host bytes. These counts exclude model weights and execution workspace. The host tier uses pinned authoritative INT8 pages. Prefill puts two layer buffers in the expert loan; the read side transfers the preceding pages of the current layer, not the whole reserved context or every layer at once. The write side transfers only pages touched by the chunk. Window replay resolves the union of the selected pages on the GPU and fills misses from mapped host memory. The miss-fill bytes below are a count of logical bytes read, not a PCIe bus counter or a DMA measurement.

## Effective state

- At the first checkpoint, a 32,764-token prompt and 256 fixed rows crossed both a KV page boundary and the 32,768-cell residency limit. An all-resident 33,024-cell run and a 32K-resident run produced byte-identical logits and the state hash `8f5c5eb1c6ca2fd9`. Both ran an eight-row rejection first and kept at most three rows on subsequent windows. This checkpoint used the new runtime's prior Prefill scorer.
- At 65,536 committed rows, the eager T=1, Graph T=8 and Graph T=8 with up to three accepted rows runs produced byte-identical logits for the 256 continuation rows. They all ended with state hash `c4bf8870f902515b`. Full rejection did not change the effective state. These runs load the same SSD snapshot, with zero Prefill tokens recomputed.
- The final binary ran 257 fixed rows starting at position 8,188. Eager T=1 and Graph T=8 crossed the short/long boundary with byte-identical logits and state `40f6dcbd7942f932`, including a full rejection.
- The 261,888-token first checkpoint filled all 262,144 logical cells through Graph windows with partial acceptance. Rejecting the first eight rows left effective state unchanged. The final hash was `a34bdab2788a748e`. The first checkpoint is not a paired performance control for the final tiled-scorer runs.

## Cost

The first 261,888-token checkpoint measured 840.60 tok/s in Prefill and 62.35 committed tok/s for the T=8, keep-3 fixed-token continuation. Peak sampled VRAM was 14.87 GiB. The later runs restore the opt-in gfx906 tiled scorer (`STRATA_SELECT_SIMT=3`) used by the old Prefill dispatch.

| Cold prompt | Prompt seconds | Prompt tok/s | H2D bytes | D2H bytes | Layer-input wait | Peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 52.094 | 1,258.04 | 2,422,210,560 | 692,060,160 | 0.447 ms | 14.87 |
| 131,072 | 103.677 | 1,264.24 | 10,380,902,400 | 1,384,120,320 | 0.883 ms | 14.87 |
| 261,888 | 217.747 | 1,202.72 | 42,865,827,840 | 2,765,537,280 | 1.743 ms | 15.24 |

The first two timers include the final Prefill head. The 261,888-token timer includes the first Window pick and the DFlash2 context setup instead. The wait is summed on the Prefill compute stream. It does not measure the final writeback join separately. VRAM is sampled from `mem_info_vram_used` every 150 ms, including model load and Prefill.

| 64K fixed continuation | Time for 256 tokens | Effective tok/s | Logical miss-fill bytes |
| --- | ---: | ---: | ---: |
| Eager T=1 | 4.396 s | 58.23 | 770,377,344 |
| Graph T=8 | 1.502 s | 170.39 | 749,983,872 |
| Graph T=8, keep at most 3 | 3.901 s | 65.62 | 759,213,312 |

The continuation times include staging, Window and commit calls and logits readback. The explicit first rejection (including its check) is outside the timer. It also builds the Window on the Graph runs, including the nine long compute graph captures (228–238 ms on these runs); commit graphs are captured on first use. The miss counts include the rejected window. These are fixed-token costs, not free-generation rates.

## Generation

The cold 261,888-token DFlash2 run generated 64 tokens at **48.69 tok/s**, with 15 of 25 proposals accepted. After loading its saved state, the same 24-token extension and the same 64-token output limit produced byte-identical token IDs and equal effective target state (`e2651c5388980987`) in ordinary greedy and DFlash2 greedy. The resumed ordinary run measured **55.37 tok/s**. The resumed DFlash2 run measured **52.27 tok/s** and accepted 17 of 25 proposals. The ordinary run loads the draft pack to read the same snapshot identity, but does not execute it. These decode timers start after the first pick and include commit and, for DFlash2, context updates.

The historical `043f05566` figures were 1,222.0 tok/s for Prefill, 93.9 tok/s for DFlash2, and 15.64 GiB peak. To check the decode gap, `control-long.py` reran the FP32 Prefill Router control using the same 261,888 input IDs, 32K resident KV, 64-token output limit, draft pack, full head and confidence threshold. It measured **50.09 tok/s** in Decode (15 of 28 accepted over 49 rounds), with **15.38 GiB** peak. Its prompt timer reported **1,231.78 tok/s** for 261,887 rows, or **213.343 s** to the first token. The new runtime took **217.747 s** through its first pick and measured **48.69 tok/s** over the same output count. The two runtimes can choose different continuations, and the decode timers do not have identical first-pick and final-commit boundaries. The repeated input does not reproduce the historical 93.9 tok/s on either engine. DFlash2 did not beat ordinary greedy on the resumed turn.

## Conversation checks

The 8,191-token RAM A→B→A and SSD restore runs reused all 8,191 input IDs. The incremental 24-token append and the following 257 fixed rows produced byte-identical logits and the same final effective state as the uninterrupted run (`71f7bed1e9069e3a`). A live target Window was already captured before the RAM switch and its long compute graphs were not rebuilt. RAM switch-back took 0.160 s; the 163,206,444-byte SSD image took 1.030 s to save and 2.928 s to restore into a new binding (including allocation).

On the 8K DFlash2 run, a 184,936,012-byte SSD image includes the draft's committed K/V context. With 8,255 reused IDs and a 24-token extension, live and restored generation agreed on output tokens, final effective state, proposed and accepted counts and number of Windows. The restore into the existing address binding took 1.046 s, and the first pick came at 1.198 s including the extension. The CLI's `--check-resume` compares these two paths in one process so neither pays a rebind for restore. The CPU-only session file test passed 216 checks, including the draft extension's size bound and opt-in read. The RAM cache policy test passed 14,408 checks.

The 261,952-token DFlash2 image was 3,189,716,560 bytes. The benchmark binary took 12.423 s to save it and 14.757 s to restore into the existing binding. The DFlash2 resume reused all 261,952 IDs, processed only the 24 appended IDs, and reached the first pick in 14.924 s. Continuation tokens, effective target state, draft counts and window count matched the live continuation. These are observed file and runtime times, not a cold-device SSD bandwidth test or a RAM interleaving measurement.

The final binary also mounted this long image, ran a different 8K conversation, and switched back using RAM. Parking the long state took 0.072 s: the in-RAM image was 3,189,722,456 bytes, of which 3,101,511,680 KV bytes were retained from the mounted image and not captured again. Switching back took **0.281 s** and reused 261,952 IDs. With 24 new IDs, the first fixed Window output arrived in **0.496 s** from switch-back, excluding the full-state validation hash. The direct SSD path on the same binary took **16.529 s** to restore and **17.000 s** to the first fixed Window output. RAM and SSD produced byte-identical logits for the extension's last row and the next 128 fixed rows, and ended at `18cd703c505eb5d7`. Only one set of long compute graphs was captured in the RAM run. This test compares fixed Window output latency, not HTTP TTFT.

The CLI caches complete committed prefixes, not arbitrary rewind points inside an image. An exact restored prefix can be used for fixed continuation without rereading a token. Greedy generation takes at least one new prompt token to obtain its next pick. SSD paths are explicit; this CLI does not spill RAM evictions to disk automatically.

For the next round, keep the RAM switch and SSD load times separate. Restoring a 3.19 GB file remains much slower than a RAM switch on this system, even though neither path recomputes the prefix. Use the saved same-input decode control before attributing changes in the historical decode rate to Window or KV transfer cost.
