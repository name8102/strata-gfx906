# Workstation HTTP runtime

The Workstation build runs `strata --serve` behind the existing Python service. The development binaries in the migration archives before the cutover are named `strata-runtime`. Set `runtime` to `workstation` in the development run configuration and give it the path to this executable in `exe`. Keep the installed model name and tokenizer. Put the runtime's CLI options in `args`; the server does not add legacy placement and drafting options to this mode. For this model the main options are:

```text
--pack DIR --native GGUF --ple-gguf GGUF --expert-profile FILE
--max-context 262144 --kv-resident 32768 --session-cache-mib 8192
--draft-model PACK --draft-vocab terminal/data/draft_vocab.bin
--draft-tap block-input --draft-conf 0.55 --window-width 8
```

Use an absolute vocabulary path if the service runs from another directory. Omit the draft options for ordinary Decode. With a draft pack and no vocabulary file the runtime uses the full native head. The installed service instead used a 106,299-row Q4_0 draft head; `--draft-vocab` uses the same vocabulary (`b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`) and the existing Q4_0 quantizer. The draft head does not change target weights or the target sampler.

The Workstation runtime serves text and Qwen4 image input on one inference GPU. To enable images, keep the run configuration's `vision` object and point its `exe` to the installed CPU `strata-vision` reader. Keep the deployed `mmproj` and `model` paths. The reader is a separate process and does not borrow the engine's VRAM. The archived performance slots are text-only. Do not reuse the legacy engine arguments unchanged.

A [production 512K capacity check](production-512k.json) crossed the 256K boundary, then saved and restored the long session after a restart. It used a repeated synthetic prompt and does not establish long-context retrieval quality. The model's RoPE remains unscaled. The Workstation runtime supports INT8 KV only; the old engine's FP16 option is not implemented in this runtime.

The [production cache check](production-cache.json) reproduced a missed common prefix on history rollback. The [development branch check](branch-cache.json) covers the replacement behavior: subsequent branches reuse the deepest retained checkpoint that matches their token and image prefix. It includes long history, tool-result rollback, cache slot churn, and an exact first-logit comparison after restoring a long snapshot. The development build was not deployed.

The HTTP server accepts requests before the text model has loaded. The first inference request or `POST /load` prepares the host model and binds it to the GPU. Set `idle_unload_s` in the run configuration (or use `--idle-unload SECONDS`) to change the default of 900 seconds. Set it to `0` to disable idle unloading. Idle unloading releases the GPU binding but keeps prepared weights and sessions in RAM. `POST /unload` also releases the RAM tier and the next request loads the model again. Use `/health` to check GPU residency; `/v1/models` lists the model in both states. The [residency and branch measurements](model-residency.json) distinguish load and release times from the time for the driver to return VRAM.

The Python server keeps its request FIFO, authentication and model, template and tool handlers. Set `slot_save_path` to a dedicated directory to use its existing explicit save and restore API, `POST /slots/0?action=save|restore`. These are named files, not automatic spill files. The runtime leaves 4 GiB free when writing and does not remove operator-named files. RAM parking uses the configured byte limit. The matcher does not use session IDs. It can reuse the common system and tool prefix of independent requests, a previous assistant boundary, or a periodic Prefill checkpoint. A rewind reuses target K/V and restores recurrent state at that checkpoint. An older boundary that is no longer retained can require more Prefill. The draft ring for a historical checkpoint is rebuilt from new target taps, not from the abandoned reply.

## Initial checks

The Workstation test archive is `/data/llm-reference/strata-http.AM67IYet/`. `verify-http` holds the loopback run's requests, responses and logs. Tests used ROCm 7.14, a single MI50 at 125 W, the deployed IQ3_XXS model with BF16 PLE, INT8 K/V, and 32,768 resident cells out of 262,144 logical cells.

- Valid API key: `/v1/models` and regular and streaming chat succeeded. An unauthenticated request returned 401. The SSE content assembled to the same answer as the regular response. Two requests with the same seed and sampling settings returned the same text.
- A forced `lookup_value` call produced a tool call. The next request supplied its tool result; the assistant reported the result.
- A cold 8,038-token chat reused zero tokens. After a different conversation, retrying that chat reused 8,033 tokens and read five new tokens. After a save and service restart, the next turn reused 8,041 tokens and read 15 new tokens. The request logs show one long compute-graph capture in each engine process, not a new capture on each conversation switch.
- A streaming client disconnected during a roughly 32K prompt. The service recorded cancellation, with zero generated tokens, and the next chat completed.
- The `http-long` run used the Q4_0 draft head and alternated 32,736- and 261,836-token chats. Both were cold on first use. HTTP measured 26.307 s and 203.512 s in the prompt phase, respectively (1,244.4 and 1,286.6 new tok/s). The RAM retries reused 32,731 and 261,831 tokens; both read five new tokens. Their prompt phases took 0.854 s and 0.757 s, including conversation selection and state restore. The long turn produced only three tokens, so its reported decode rate is not a throughput benchmark.
- The same long test wrote a 3,235,715,104-byte file in 17.184 s. After an engine and server restart, explicit restore took 15.873 s. The next request reused 261,831 tokens and processed five new ones in 0.379 s. The restore was a separate HTTP call; do not interpret 0.379 s as SSD-to-first-token latency.
- The session codec passed 221 checks before the vision change, including bounded prediction payloads with and without DFlash2 context. The existing Python tests for context overflow, tool-result formatting, API keys, script startup, and cancellation passed 38 checks.

## Vision checks

The independent CPU reader encodes and projects images to the existing SVE1 format. The Python server passes those records to the engine; Chunk-major Prefill substitutes the projected rows for the input embeddings and keeps the image-pad IDs for PLE. The target uses interleaved M-RoPE. Flash and Indexer position tables retain fixed device addresses, so text and vision replay the same Window computation with their respective Graph variants. Snapshots store image identities and grids, not the original pictures or the full projection arrays.

`vision-http` in the Workstation archive records the synthetic OCR and chart requests. The server read `ORCHARD`, read `ORCHARD, GARDEN` from two images in order, and selected the taller bar `B`. Replacing the single image with another of the same dimensions changed the answer to `GARDEN` and reused zero tokens. A text-only turn after vision completed. After interleaving other requests, the OCR retry reused 98 of 103 prompt tokens. After a save and server restart the next turn reused 107 tokens and answered with the word read from the image. Ordinary greedy and DFlash2 greedy returned the same single- and two-image OCR answers. All workload assertions ran before a stray last line caused the first harness invocation to exit nonzero.

The first OCR request measured 0.902 s in the engine's prompt phase (103 new tokens) and 1.358 s at the client. The CPU reader's recorded preparation was 6.90 ms, and its major tower stages totalled about 384 ms; the difference between engine time and client time is not itself a measured encoder time.

The `vision-pair` archive sends the same 79 token IDs and the same external projection (60 rows, grid 12 × 5, width 2048) to both engines. The `043f05566` FP32 Router control and the new runtime both read `GARDEN`, but their first-logit top IDs differ (760 and 13159); old-to-new first-row KLD is 0.66522. Their greedy continuations are not identical. This is one same-input comparison, not visual-logit parity or an isolated M-RoPE error measurement.
