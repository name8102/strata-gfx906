# Workstation Decode latency investigation

The three archived binaries ran on the same MI50 at 125 W, with the model, input, resident K/V limit and tuning table from [the compute-layer comparison](../compute-layer.md). For the 8K fixed-T=1 probe, the 512-token continuation repeats the original follow sequence, and the CLI writes logits to `/dev/null`. The device-to-host read still runs. The 32K Greedy probe stops at EOS after 276 tokens in both binaries. Its anchor Window belongs to the CLI prompt phase, not the decode timer.

## Findings

- **The stable path did not regress.** At 8K, the steady HIP Graph interval medians for `baddea657`, `8dec341ac` and `16f66adc6` were 15.93, 15.89 and 15.84 ms. The trace comparison between the last two builds has the same 1,390 kernels per Graph, in the same order and with the same launch geometry. The median kernel spans differ by about 5 µs. At 32K, Greedy ran at 60.23 and 60.05 tok/s on `8dec341ac` and `16f66adc6`, respectively, with identical token IDs.
- **Cold capture and replay tails can reverse the earlier 125 ms difference.** In the 8K probe, `16f66adc6` was about 32 ms faster in initial capture and 92 ms faster from input upload to completion over the first 127 steps. First replay took about 19 ms in all three builds. The faster cumulative result does not mean that steady kernels are faster: the direct control had 34 event intervals of at least 22 ms, against none in that candidate run. Fixed-T=1 CLI time includes initial Window creation and capture; it excludes writing the logits file.
- **The long tail is a loss of GPU progress while a dispatch is outstanding.** The profiler charges the elapsed time to different in-flight kernels, not to a consistent slow kernel or a visible gap between kernel records. For the largest intervals on the control, all samples inside each interval report 0% busy and 19–22 W. D2H DMA itself stays below 0.086 ms in both traces. A slow pageable readback can therefore reflect a wait for the Graph to finish, rather than a slow transfer. The profiler also saw a 12.45 ms dispatch outlier in the new build. Treat these as occasional stalls, not a change in the steady rate.

The measurements do not identify what stops queue progress at the driver or firmware level. The historical 38.13 tok/s run lacks a phase trace; the current 32K pair did not reproduce it. No compute or production configuration changed, and the prior logits, state, T=8 and DFlash2 results remain applicable.

## Records

`phase-analysis.json` summarizes the HIP API and event probes; `rocprof-graph-comparison.json` groups the profiler's records by Graph launch correlation ID and excludes copies outside the Graph. These two timing methods have different boundaries: the event interval can include queue and submission delays, while the trace span starts at the first dispatch and ends at the last one. The `*-tail-kernel.csv` and `*-tail-telemetry.jsonl` files preserve the original records for dispatches of at least 5 ms and the telemetry samples inside those intervals.

The complete traces, command inputs and telemetry are in `/data/llm-reference/strata-decode.uxmiXm/` on Workstation. Both collection drivers returned an error from a stray `PY` after the last workload had completed. The retained workload logs, expected event counts and trace files were checked directly; no completed workload was rerun.
