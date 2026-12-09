# Workstation 32K Prefill controls

The three cases use the same single MI50 at 125 W, ROCm 7.14.0, rocBLAS `5.5.0.cd957402309`, the deployed IQ3_XXS model and BF16 PLE, INT8 KV, 262,144 cells of capacity and 32,768 resident cells. Both binaries match the SHA-256 values in [the native HIP record](native-hip.json). The native executable is the saved `c4e533063` build. The subsequent engine diff through `39d463e88` changes only test code and test registration.

| Case | Engine and table |
| --- | --- |
| Control | `043f05566`, FP32 Router enabled, V1 table interpreted by the old code |
| Native | Native HIP, the same V1 table interpreted with its correct physical pitches |
| Compact diagnostic | Same native binary, V2 diagnostic table from the previous compact-output isolation run |

The compact diagnostic is an experiment, not a tuning recommendation. It submits the old solution at the actual compact pitch without changing the pitch or the lookup code. The control and native binaries use the same runtime library files.

## Fixed-token CLI

Each process read the same 32,768 archived token IDs. Chunk size was 8192, and the last prompt token went through T=1 Window, leaving 32,767 tokens in the batched Prefill measurement. No DFlash2 or timer was active. Expert cache fill reported 10,240 of 10,240 slots for each build before Prefill borrowed slots.

| Case | First run (tok/s) | Second run (tok/s) | Mean Prefill time (ms) |
| --- | ---: | ---: | ---: |
| Control | 1397.1 | 1387.4 | 23536.2 |
| Native | 1387.0 | 1383.6 | 23653.5 |
| Compact diagnostic | 1393.5 | 1392.4 | 23523.5 |

The physical-pitch build took 0.5% longer here. The 13–14% regression from the archived HTTP tests does not reproduce on this workload.

## Paired HTTP diagnostics

The archived request generator made a single 32,768-token chat input. The three development servers used the same saved request, DFlash2 configuration, and warm-up sequence (short prompt, then 8K). The 32K run had no reused tokens in any case. Phase events and rocBLAS logging were on, so compare these results with each other, not as new operating targets.

| Case | Prefill (tok/s) | Prefill (ms) | Batched GPU timeline (ms) | QSA projections (ms) |
| --- | ---: | ---: | ---: | ---: |
| Control | 1327.1 | 24692.1 | 24277 | 1593 |
| Native | 1153.3 | 28412.0 | 27958 | 3637 |
| Compact diagnostic | 1208.1 | 27124.4 | 26672 | 1722 |

The native run again lost 13.1% of Prefill throughput. Restoring the compact selections removed 1915 ms from the QSA projection phase, which accounts for most of the added time in that phase. The net Prefill gain was 1288 ms out of the 3720 ms gap. This is not a complete explanation of the regression. The remaining 2432 ms was spread across the GPU timeline, notably the grouped expert phase (8131 vs 7450 ms), GDN (4597 vs 3955 ms), and QSA attention (3021 vs 2684 ms). The compact diagnostic also had an unusually slow grouped expert phase at 8K; these single instrumented runs do not establish a separate cause there.

The batch ran three chunks at T=8191 and one at T=8190. The rocBLAS call trace and zero reported refusals give these changed dispatches. `ldc = ldd` in FP16 elements; both inputs and accumulation are FP16.

| `(T, N, K)` | Physical pitch | Calls | Control and compact diagnostic | Native |
| --- | ---: | ---: | ---: | --- |
| `(8191, 512, 2048)` | 512 | 240 | `-605559636` | rocBLAS default |
| `(8190, 512, 2048)` | 512 | 80 | `-605559636` | rocBLAS default |
| `(8191, 8192, 2048)` | 8192 | 90 | `-605559648` | rocBLAS default |
| `(8190, 8192, 2048)` | 8192 | 30 | `-605559648` | rocBLAS default |

The corresponding pitched products retained their solution. The FP32-output Router also retained its path (160 products, pitch 256). Retune the compact products at their real pitches and the token counts seen in service, not only at T=8192. Check the remaining phases with a same-build comparison before attributing their differences to kernel changes. The MoE `wait copy` and `dequant` phase marks together account for 68, 48, and 89 ms in the three runs; they do not measure the dense projection's scratch dependency.

## Odd-chunk CLI event sample

A separate probe measured the four actual GEMM shapes by placing HIP events around successful rocBLAS calls. It used the first 32,764 IDs of the archived prompt, with a maximum chunk of 8191, so the batch had the same T values as HTTP. These are sums of stream event intervals and include dispatch effects from the probe. They are not pure kernel times or an estimate of the HTTP critical path.

| `(T, N, K)` | Pitch | Calls | Control (ms) | Native (ms) | Compact diagnostic (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(8191, 512, 2048)` | 512 | 240 | 361.4 | 422.7 | 362.4 |
| `(8190, 512, 2048)` | 512 | 80 | 121.1 | 140.7 | 122.1 |
| `(8191, 8192, 2048)` | 8192 | 90 | 1856.1 | 1879.4 | 1865.1 |
| `(8190, 8192, 2048)` | 8192 | 30 | 621.1 | 629.6 | 624.2 |

The raw-FP16 compute stream's wait for dequantization to publish scratch took 11.26, 11.58, and 11.26 ms over 1000 sampled waits each. The producer stream's wait for the previous GEMM to release scratch mostly overlaps compute and is not added to that count. The QSA projection phase stayed near 1.6 seconds in all three CLI samples, even with the same odd T values. Thus, neither T alone nor the sampled dense wait explains the service penalty. The service QSA phase remains the place to collect address alignment, library default kernel identity, and kernel time when retuning.

## Artifacts

The Workstation archive is `/data/llm-reference/strata-vertical-phase1.Mmx2CxTf/`. It contains both executables, their CMake caches, compiler commands, resolved library paths, checksums, both tuning tables, input files, and per-run command and environment records. See [the raw phase log excerpts](vertical-prefill-phases.txt). The binaries are development controls. No production package or service was changed.

To rerun, copy the inputs, scripts, tables, binaries, and build records to an empty Workstation directory. From that directory, with the GPU otherwise idle at 125 W:

```sh
flock -n /tmp/mi50.lock /data/llm-reference/python/bin/python3 compare.py \
  control-1 native-1 legacy-pitch-1 legacy-pitch-2 native-2 control-2
```

For the HTTP run, use the Python interpreter from the archived `http-clean/bin/strata-serve` wrapper (it includes Jinja2): `flock -n /tmp/mi50.lock "$python" compare-http.py "$PWD"`. The server binds to loopback. Keep the archived HTTP source and the request JSON files in place for this rerun.

Run `flock -n /tmp/mi50.lock bash compare-waits.sh` for the instrumented odd-chunk CLI sample. Its saved preload probe measures event intervals without changing either engine binary. The separate ROCProfiler launch trace stalled after Prefill during the CLI window graph and did not produce a usable trace.
