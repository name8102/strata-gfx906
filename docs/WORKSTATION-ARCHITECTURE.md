# Workstation 主推理引擎：目标架构与选择性迁移方案

## 1. 决策与范围

本设计以 `workstation@b3d651b2e` 为源码基线，以 `043f05566` 启用 `STRATA_GFX906_ROUTER_F32=1` 为计算基线。此前的 [执行层调查](https://github.com/name8102/strata-gfx906/blob/2b98845a317dd4f056d4c5336f2532aee7d71c02/docs/WORKSTATION-EXECUTION.md) 和 [数值交接](WORKSTATION-NUMERICS.md) 是事实依据。本文件确定架构和迁移范围，取代前一份调查报告中渐进式重构的实施建议。

采用**选择性迁移、重建主引擎组织结构**的方式。优先完成 Workstation 实际需要的能力，复用现有成熟 GPU 内核、量化实现、异构内存管理及会话恢复算法；不要求完整移植 Strata 的全部功能。当前没有生产部署需求，可以直接重组或重写不合理的上层代码，不要求所有旧构建目标在开发过程中持续可用。

首批能力：

| 必须完成 | 具体范围 |
| --- | --- |
| 模型 | 当前 Qwen4-35B-A3B（q4_lite geometry），部署用 GSQ-RCO IQ3_XXS 主分片及 BF16 PLE；支持其实际使用的全部权重格式 |
| 模型计算 | HC、Router、共享与路由 MoE、QSA、GDN、PLE、embedding、LM head |
| 后端 | 单卡 HIP gfx906，ROCm/rocBLAS，现有逻辑 32-lane 公共内核及原生 Wave64/DOT4/DOT2/DPP/LDS 内核 |
| 执行 | Chunk-major Prefill、T=1 Decode、DFlash2 Verify 及 accepted-prefix commit；保留全驻留快路径及长图预捕获 |
| 内存 | GPU 专家驻留、Prefill 借用及归还专家槽、主机专家源/预取、异步 DMA、现有 KV 分页及 host spill、INT8 KV |
| 会话 | 256K 上下文容量、前缀复用、交错会话恢复、必要的 RAM/SSD 快照及实际使用的请求调度 |
| 入口 | CLI 固定 token 测试及生成；现有实际使用的 OpenAI 兼容 API（认证、流式输出、工具调用、聊天模板、多轮会话） |
| 开发 | 独立 FP32 参考、局部 FP64 回放、真实 dispatch trace、性能基准；不另建高精度生产引擎 |

暂缓迁移：整段 Layer-major Prefill、MTP 与其他草稿策略、多 GPU/远程专家/张量并行、CPU 专家计算、CUDA（SM60/75 等）、RDNA、SYCL、Metal、其他模型家族、独立 q4lite/Q4Engine、旧非 native 单 token 执行器、历史调优规则和非必要兼容入口。只有首批功能真实依赖的最小组件才随之迁移；例如 CPU 读取与搬运专家权重不等于 CPU 专家计算，多个会话交错不等于跨请求 GPU 合批。多模态如需保留现有图片能力，复用已有外部 vision 工具接口，独立视觉编码器及生成模型不纳入重构。

上述暂缓项由 Git 历史保留，不在新主引擎中维护未迁移的备用路径、空后端或占位抽象。后续出现实际需求时再接入。设计不以旧功能数量或完整兼容为验收指标。

## 2. 源码依据与核心问题

- [program/generate.cpp](https://github.com/name8102/strata-gfx906/blob/be5a78441/engine/src/program/generate.cpp)：26,410 行，engine_main 内混合模型装配、资源规划、服务、会话及推理调度；应重建运行时所有权，而不只是拆分 lambda。
- [prefill/prefill.cpp](https://github.com/name8102/strata-gfx906/blob/be5a78441/engine/src/prefill/prefill.cpp)：10,473 行，run_impl 约 4,400 行，lm_run 另有独立模型层组装。调度与模型计算需要分离。
- [core/verify.cpp](https://github.com/name8102/strata-gfx906/blob/be5a78441/engine/src/core/verify.cpp)：7,053 行，record_window 同时组装模型计算、驻留路由、异步依赖，Verifier 又持有 Graph、批处理、提交、流水线。
- [prefill/gemm.cu](../engine/src/prefill/gemm.cu)、[gemm.hpp](../engine/include/strata/prefill/gemm.hpp)：GEMM、转换、库选择、调优及 scratch 所有权混合，输出 pitch 没有正确进入调优身份。
- [core/session.hpp](https://github.com/name8102/strata-gfx906/blob/be5a78441/engine/include/strata/core/session.hpp)：SessionState 持久状态与旧单 token 执行器 scratch、残差、pinned handoff 混合。
- [基线 HIP 构建](https://github.com/name8102/strata-gfx906/blob/2b98845a317dd4f056d4c5336f2532aee7d71c02/engine/cmake/backends/hip.cmake)：STRATA_HIP_GFX906 强制开启 STRATA_ENABLE_CUDA，创建 CUDA::cudart / CUDA::cublas 的 HIP 替身。两套 HIP 兼容目录及构建入口导致后端身份、能力和架构混淆。
- [core/layer.cpp](https://github.com/name8102/strata-gfx906/blob/be5a78441/engine/src/core/layer.cpp)：部分计算路径动态按字符串查找权重角色，不适合作为新的统一计算模型。

## 3. 目标架构与依赖

```text
Application (CLI / HTTP)
        |
Inference Runtime (assembly, request scheduling, generation, drafting)
        |
  +-----+-------------------+
  |                         |
Prefill Executor         Window Executor
(chunk-major)            (Decode / Verify / Commit)
  |                         |
  +------ Qwen4 model execution ------+
         layer stages / bound weights
                     |
            Operators / numeric formats
                     |
          HIP backend / gfx906 kernels

Cross-cutting owned resources:
  model/weight storage
  sequence state / snapshots
  memory / residency / transfers
  execution streams / events / scratch / graphs
  diagnostics / trace / replay
```

依赖原则：应用不直接管理 GPU 资源；Runtime 负责生命周期和调度；Executor 负责执行次序、批次与窗口；Model 定义层计算、角色和状态语义；Ops 表达数值契约并选择实现；Backend 负责设备 API、计算库和内核。共享资源由对应所有者提供借用视图，不通过一个全能 EngineContext 传递所有内部数据。

不引入通用计算图解释器、通用 Tensor 框架、运行时算子注册表或每算子虚函数链。允许直接调用、静态类型、编译期特化和预绑定计划。保留内核融合与 Graph capture。

### 目标源码组织

以下是新主引擎的目标目录，头文件按同样的职责组织。不是每个名字都必须生成单独文件；同一职责可在适当大小的文件中合并。

```text
engine/
  src/
    app/                    main, cli, server
    runtime/                engine, builder, config, scheduler,
                            memory placement, speculative/dflash2
    executor/
      prefill/              chunk_major, expert_schedule, pipeline
      window/               execute, commit, graph
    model/
      weights, binding, embedding, head
      qwen4/                layer, hc, router, moe, qsa, gdn, ple
    ops/                    projection, activation/quant,
                            moe, attention, recurrent, elementwise
    backend/
      gpu/                  shared kernels and device primitives
      hip/                  runtime, rocblas, gfx906 native kernels
    state/                  sequence, kv, recurrent, prefix, snapshot
    memory/                 arena, scratch, expert_cache, expert_source,
                            residency, transfer
    diagnostics/            dispatch, trace, profile
    artifact/               existing GGUF/pack reading
    quant/                  existing weight/block formats
    platform/               host OS facilities
  include/strata/           matching public and internal contracts
  cmake/                    small backend/target definitions
  tests/                    operator and execution regression
  bench/                    relevant micro and end-to-end benchmarks
```

复用已有独立模块，避免仅为目录命名搬迁无关代码。新主引擎完成后移除被替代的旧主引擎入口、重复实现及失去调用方的代码。未迁移的独立工具或模型如不属于新引擎依赖，不需要为它们适配新接口；源码历史可回溯。

## 4. HIP 一等后端

构建入口使用 `-DSTRATA_BACKEND=hip -DCMAKE_HIP_ARCHITECTURES=gfx906`。本轮仅需实现 hip/gfx906，未知或未实现的目标应明确拒绝，不建立空 CUDA/RDNA 后端。

迁移当前性能最好的 STRATA_HIP_GFX906 实现，而非切换到 docs/GFX906.md 中已弃用的旧 HIP wave64 文本路径。将其已有的数学实现和专用优化直接纳入新 HIP 目标。移除强制启用 STRATA_ENABLE_CUDA、伪造 CUDA:: 库 target 和以 CUDA 身份选择 HIP 功能的机制。CMake 直接链接 hip::host、roc::rocblas、必要的 roc::hipblas。legacy 开关只在确有迁移需求时短期解析，最终不保留第二条构建路径。

后端、架构与能力分别表达：HIP 不等于 Wave32，gfx906 不等于 CUDA。设备能力来自实际目标、运行时和库支持，而不是继承 CUDA 默认值。保持基线的最大 Verify 窗口、编译 flags、数学策略和库版本，避免构建迁移隐式改变默认值。

合并两个 HIP compat 目录的必要组件。公共宿主代码使用 gpu::Stream/Event/Graph/Device/Error 等明确类型及内联 runtime 操作；HIP 实现直接映射原生 API。CUDA 风格内核语法和无成本兼容别名可在共享内核内部保留，不作为公共宿主接口。不能把无对应语义的 CUDA 功能伪装成 HIP 支持。

明确区分物理 wave 和逻辑计算组。现有以两个逻辑 Warp32 运作的内核按原语义迁移，已有 gfx906 Wave64/DOT4/DOT2/DPP 内核作为正式架构实现。归约、shuffle、ballot、同步及掩码必须具有明确组宽；不进行未经实测的全量 Wave64 改写。rocBLAS solution 调优、pitch、拒绝及 fallback 归 HIP GEMM 后端管理。

## 5. 模型、数值表示和算子契约

模型装配阶段一次绑定每层权重角色。沿用 WeightTable、WeightRef、NativeDense 和 NativeExpertLayout 的有效加载/布局实现；将名称解析和格式校验前移，生成借用实际权重存储的 Qwen4LayerWeights（HC、Router、MoE、QSA、GDN、PLE 分组）。不复制权重，不把所有权重反量化常驻。

Qwen4 统一定义：
1. PLE（指定层），HC read；
2. GDN 或 QSA，HC write；
3. HC read，Router 与共享专家准备；
4. routed/shared expert 计算及 combine，HC write。

模型操作暴露真实调度边界：attention_half、prepare_experts、finish_experts。共享权重角色、数学语义、精度与布局契约、状态更新及可共享的实现。专家调度可在 prepare 与 finish 之间选择驻留或流式访问。首批只实现 chunk-major；这些边界允许后续接入 layer-major，但不提前实现它。

Window 使用相同模型角色和数学契约；允许现有小行 GEMV、融合路由/驻留 plan 和小窗口内核一次覆盖多个模型操作。不能强制 Window 调用大批量 GEMM 或把融合中间量写回显存。普通 Decode 是 T=1，不建立另一套模型执行。

### 数值与布局

轻量视图明确 Storage、Arithmetic、Layout；例如 MatrixView<Storage>{ptr,rows,cols,pitch_elements}，PackedWeightView{bytes,type,rows,cols,row_bytes}。FP16、BF16、FP32 使用不同语义类型；Q8 FP32-scale 36B、Q8_1 half2 36B、H15 68B 是不同格式，不因尺寸一致而混用。复用现有 quant 类型/块格式，明确 token/rank/expert 到 grouped row 的映射。

ProjectionPolicy 分别表达激活与权重操作数类型、累加器、输出、epilogue、beta 等。实际 leading dimension、物理 pitch、transpose、对齐、库/设备及 solution 适用条件进入 GEMM 身份。FP32 行中的 pitched half 与 compact half 由明确 half view 表达；in-place widen 是显式 epilogue。保留 GDN alpha/beta 两次原形状 GEMM 和原 pitch，保留 HC 半精度直接消费，不能为了统一接口重新引入完整 FP32 临时量。

Gemm 拆成 Projection（数学与 epilogue）、Weight preparation（解量化/转换、ping-pong）、HIP GEMM（rocBLAS/原生实现及调优）。统一实际相同的 half launch 与回退逻辑。先保持现有 arithmetic，单独修正错误的 layout identity 和回退精度。保留 legacy 调优表的实际 pitch 语义并转换为新 key；记录真实接受的 solution 或替代路径。

Router 的大批量策略固定为已验证的 FP16 operands + FP32 accumulation + FP32 output，使用现有 FP32 路由选择。小窗口保留已有高精度 GEMV 和融合路径。精度要求来自 Router 操作，不由执行器各自决定。未来接入 layer-major 时复用该策略，不再复制旧 BF16 投影选择。

QSA 的 KV codec、实际 scale、page map、visible prefix、selection tie/mask 语义归同一操作/状态契约；保留 prompt 与 window 专用 scorer/attention。GDN 持久状态 FP32，保留 WY 的原计算及舍入点、小窗口递推和 commit-only 更新。HC 保留保守融合及 compute-owned scratch；PLE 保留真实 history/token 顺序和独立 ready 依赖。

## 6. 所有权和执行

**SequenceState**：committed position、token/history、GDN recurrence/conv、QSA KV/indexer、PLE normalized history/previous tokens。只包含会话持久数据和必要元数据。快照只处理已提交状态。

The Workstation keeps fast-math RoPE angles. A precomputed angle table changes the last bits and is not a resource option. Do not allocate a table that this policy does not read.

RAM and SSD images use the same INT8 layout as the resident sequence and Prefill staging. The CPU host backing is authoritative when KV is streamed; GPU slots are replaceable. A prefix restore must mount its running-state checkpoint: KV alone cannot restore the GDN recurrence or the moving index row. Only complete unchanged pages and completed index rows can be shared when a branch is parked. A branch that writes a new suffix must not modify the donor's host segments. On a switch, skip a KV range only if the destination image shares the same host allocation and the active sequence has not rewritten that range. Equal tokens do not prove equal KV bytes: different Prefill and Window schedules can produce different rounding. An immutable GDN checkpoint can serve several branches. Charge shared allocations once, including while another image is being parked or restored.

Checkpoints retain the first reusable prompt boundary and limit gaps between later boundaries. They carry the recurrent state, which is large even when a turn adds only a few tokens. Use existing chunk boundaries for periodic checkpoints instead of making the Prefill loan and staging plan depend on a separate checkpoint schedule. An exact saved live state may also restore the prediction and DFlash2 ring. A historical checkpoint restores the target but starts the draft ring from new target taps; proposals from the abandoned branch are not reusable.

Snapshot operations finish before returning. For short prompts, saving recurrence at multiple boundaries can account for a substantial part of the time to first token. [Single-request measurements](workstation-results/single-request.json) support overlapping each device transfer with the preceding host copy inside the capture. This keeps one pinned buffer per copy thread and requires no background owner or second GPU image. Keep the disk wire format and model identity checks; reject non-Workstation state rather than adapting it.

**ExecutionContext**：活跃 residual/activation、临时缓冲、arena slices、stream/event、expert staging、graph bindings。由执行器/设备持有或按活跃请求租借，避免每会话重复持有旧 executor scratch。计划大小、实际 carve 和重绑定采用同一 layout 描述；不增加逐 token 分配。

**Memory/Residency**：权重设备存储、ExpertCache、ExpertSource、host staging/DMA、Prefill loan/refill 的所有权及可见性。保留现有有效实现，确保归还借用槽并发布 residency 后进入全驻留 Verify。不要为了组织结构重写内存调度或把全部专家展开。

Full expert residency is a Workstation requirement during execution, not an adaptive cache policy. Prefill can borrow a large tail of the expert arena. Its refill source is the same native host image that restores GPU residency; a separate standby image would duplicate the largest allocation. Keep the prepared host image and session state independent of the GPU binding. Registration and mapped aliases belong to the GPU binding, not to the lifetime of the weights. Registration failure must be a load error, not a pageable or CPU-compute fallback. Do not clear payloads that the loader or executor overwrites before use. Initialize alignment tails and persistent recurrence and index state.

**Async**：反量化双 scratch 槽以 producer-ready / last-reader-release 表达所有权，side-stream 与 compute fallback 必须正确 join。强制复现小 scratch/转换失败/row-slice 路径，修正已识别的跨流依赖缺口。HC scratch 保持 compute-only；PLE host upload 与设备输入发布分别管理；不把 PLE ready 混入 expert-only 信号。正常路径不增加无用同步。

**Graph**：Window graph 管理独立于模型计算。QSA 按 Verify 窗口最后一行所需的索引范围选用少量固定档位；分数 scratch 的行距可以缩小，不能缩小持久 indexer 的寻址范围。档位必须容纳最后一行的移动索引块，不改变各行自己的选择规则。保留全容量图的启动捕获，较小档位首次使用时捕获。精确性与性能样本见 [Window 档位验证](workstation-results/qsa-window-tiers.json)；它不测量长上下文近似共享带来的收益。

**Commit**：WindowResult 引用已有暂存状态，commit(accepted_prefix) 统一有效 KV、indexer tail、GDN recurrence/conv、PLE history/token 的提交语义；不复制整个会话或每 proposal 全量状态。T=1 self-commit 保留为等价快速实现。拒绝行的 KV bytes 可以留在不可见区间，恢复/回滚验证只比较有效提交状态。

## 7. 运行时和分派

以清晰所有者重建 generate.cpp 的有效部分，而不是将原 engine_main 及 lambda 整体迁移：
- ModelResidency: Keep the host model and sessions across device bindings. The request FIFO is the only owner of load and park commands. Do not capture a graph until the new device addresses are bound.
- MemoryPlanner：当前单卡容量、expert residency、KV 和 Prefill loan 规划；复用现有 plan 成本计算的相关部分。
- InferenceEngine：建立/绑定序列、prefill、窗口生成、commit、会话生命周期。
- Scheduler: Keep one owner of the GPU. Admit another sequence only if its current extent and running state fit. The Window batch width counts rows, not requests: pack compatible rows for the Router, MoE, and output head. Only the request that owns a row can advance its PLE, GDN, QSA, or sampler state. Cache a batch graph against the bindings and shapes it captured, not against request IDs or token positions.
- Prefill scheduling: Return the expert loan and finish the transfers that publish state before Decode can run. Do not yield from a progress callback with experts still on loan. Compatible prompt chunks share a loan and a packed MoE pass. When Decode is ready, interleave short prompt units with bounded Decode bursts. A streamed prompt that still fits the existing device slots can also retain its prefix in those slots between units. Keep the host KV image current: a later attention selection or a session restore must not require the transient Prefill placement.
- SpeculativeDecoder: DFlash2 proposes deterministic tokens. Match each proposal against the target draw at that absolute position. A draw after a rejected row has no effect on the request or its future draws. This keeps the same target distribution as ordinary Decode, without requiring draft probabilities for rejection sampling. Capture Verify and its prefix-commit graph before running either. A narrower retry is safe after a capture allocation failure, not after a launch or execution failure. [Single-request measurements](workstation-results/dflash2-device-verify.json) show fewer host waits for Verify, but no clear throughput gain on the short paired workload.
- ConversationStore：复用当前 prefix、RAM/SSD snapshot、恢复、回收策略。
- Application：CLI、HTTP、请求与响应转换，调用同一 InferenceEngine；不直接操作 GPU 槽、Graph、PLE 或算子。

[Concurrent validation](workstation-results/concurrent-execution.json) separates admission and stream latency from aggregate throughput. The short paired workload retained identical output tokens, but the eight-request case was slower than serial. Packed bulk Prefill used less wall time in its pair. The packed shape can change low-precision dispatch and logits, so equal-length generations are not a bitwise numerical check. Mixed execution reduces repeated prefix transfers when the device slots can retain the prefix, but still pays for the expert loan at each yield.

DeviceCapabilities、ComputePolicy 和具体执行绑定在初始化形成；配置只解析一次，保留当前实际使用的开关和有意义的诊断控制。不要复制各型号历史 defaults 或增加通用策略语言。运行时仅根据真实动态条件选择必要变体（T、上下文长度、专家密度、实际驻留情况等）；Graph replay 不重复 host dispatch。

## 8. 真实 dispatch 取证

随着相关算子迁移直接加入有限采样，不另建完整诊断执行器。复用基线执行层调查的 fixture/trace 方案及现有 NixOS 参考工具。

- Dense：操作数实际 bytes、pitch、compute/output 类型、solution/fallback、epilogue 前后结果。
- MoE：mixed、Q8 codes/scales、route/row map、真实融合 Gate/Up、SwiGLU、H15 codes/scales、Down。
- QSA：实际编码/解码、dot operands、完整可见候选 scorer、selected IDs、固定选集 attention。
- GDN WY：真实 gate/beta、块输入状态、Gram/solve/delta、块末状态。
- HC/PLE/Verify：有效残差、历史与提交前后状态；区分计划、capture、replay 和实际提交位置。

正常模式不增加 GPU 写入、launch、同步、传输或大 scratch。融合内核诊断可使用同一 kernel body 的采样 specialization，需核对未采样结果与正常路径；诊断计时不可作为生产性能。回放保留完整归约维度和真实 dispatch shape。复用独立 FP32/FP64 工具，不重复建立参考。

## 9. 迁移实施顺序

Build outward from the new runtime. Move the model code, state, and operator contracts together as each real execution path needs them. Keep the old executable for comparison only; do not route the new application through `engine_main`.

| Stage | Checkpoint |
| --- | --- |
| 1. Separate state and workspace | Allocate real sequence storage and a Prefill workspace that can borrow expert slots. |
| 2. Run Chunk-major Prefill | Execute the full Qwen4 prompt in the independent runtime. Measure 8K and 32K. |
| 3. Run and commit a small Window | A fixed-token sequence passes from Prefill to T=1 Decode. Compare logits, valid state, and the first-window handoff. |
| 4. Add Graph and DFlash2 | Run complete high-performance generation, with address-bound graphs and accepted-prefix commit. Verify the retained state after rejection. |
| 5. Add long context and recovery | Use resident/host KV at 256K and restore interleaved sessions. |
| 6. Use the new engine for HTTP | Verify streaming, authentication and tool turns. Remove the old engine. |
| 7. Complete operator evidence and acceptance | Sample the actual MoE, QSA, GDN, HC, PLE and commit paths. Retune at physical pitches and compare against the saved controls. |

Stages 1–3 form one implementation unit. The earlier [32K controls](workstation-results/vertical-prefill.md) and [runtime assembly check](workstation-results/vertical-runtime-load.md) remain as baselines.

## 10. 验证与验收

### 基线

Workstation 单 MI50，125 W，生产权重、BF16 PLE，INT8 KV，32,768 resident KV cells，256K capacity，8192 chunk，DFlash2。具体命令及参考索引见 WORKSTATION-NUMERICS.md 和 NixOS hosts/workstation/llm-reference。

| 指标 | 043f05566 flag-on |
| --- | ---: |
| 固定 8K+256 mean KLD / P99 | .06919 / .825 |
| 8K Prefill / Decode | 1318.1 / 101.6 tok/s |
| 32K Prefill / Decode | 1196.1 / 79.6 tok/s |
| 长请求（261888 输入）Prefill / Decode | 1222.0 / 93.9 tok/s |
| Decode resident experts | 10240/10240 |
| Peak VRAM | 15.64 GiB |
| Interleaved restore | 262015 reused, 24 reread, TTFT .950s |

吞吐是单次基线。常规重构从正确性验证采集代表性吞吐、执行时间及显存，复用已有可靠对照，不默认重复性能测试。固定 token 或分别报告 draft acceptance；不要用不同实际生成工作量的 Decode 吞吐直接归因算子性能。只有明显异常或专项性能优化才扩大测量规模。完整功能验收集中执行；测试数量和时长不是交付指标。

### 验证规则

- 纯结构/布局迁移应保持有效数值及状态语义；优先固定 token bitwise 对照。实际有意改变算术的修改单独提交，测局部误差、整模 KLD/tails、margin 与性能。
- 复用 8K+256 独立 FP32 参考和两个 held-out 序列；不重算参考，不硬性要求本轮达到 .005。以现有修正后的精度为基线。
- 已知 .08075 → .10049 的跨构建差异在首个 T1 残差已出现。记录 fresh build/toolchain/library/solution、Prefill 末状态及 first Verify 输入/输出，定位首个差异。不要归因于未启用 Q8x16 的删除本身，也不以重现旧 KLD 阻塞架构工作。若观察或编译布局变化引起有效结果异常，先检查初始化、生命周期、同步和实际算术。
- 使用真实算子 replay 和 forced scratch fallback 检查 pitch、表示及资源所有权。T=1、正常 T=8、强制拒绝及 accepted-prefix 边界；验证短/长选择、indexer block 尾部及 PLE 历史。涉及 Graph/内存时执行长请求及 interleaved restore。
- 关键集成节点测 8K、32K，最终测 256K 容量与长请求、全部专家驻留、峰值显存和状态恢复。对比实际 launches/bytes/waits/allocations，正常模式无新增不必要开销。无需每次小修改完整回归。
- CLI 与 API 的固定输入、生成、流式输出、工具调用、多轮会话及取消按实际使用场景测试。不为暂缓能力做兼容验收。

### 结构性完成标准

1. gfx906 使用正式 HIP 构建，不伪造 CUDA target；公共宿主类型不依赖 CUDA 语义。
2. 模型层具有统一的数学语义与权重角色；精度策略无需在执行器中重复配置。
3. GEMM 的 storage/operand/accumulator/output/pitch 独立表达，actual solution 可回放。
4. Prefill 与 Window 调度保留各自高效实现，不重复定义模型数学；Decode 是 T=1 窗口。
5. 持久状态、临时资源和缓存驻留拥有明确边界；跨流复用无未排序访问；Graph 与地址绑定一致。
6. CLI 和 HTTP 共用推理运行时，应用不组装模型算子或直接操作 GPU 资源。
7. 现有融合、专家缓存借用、DMA、全驻留快路径、长图及恢复收益得到保留。
8. 无新旧双主引擎、空后端及未使用的兼容路径；移除失去调用方的代码，并报告主引擎生产代码/实际分支变化。
9. 可复用真实 dispatch trace、独立参考和测试；开发分支完成提交，暂不部署或修改 Nix 生产包。

后续能力扩展、深入数值精度优化及新的硬件内核开发以重构结果为基础按需进行。无需为未来可能的使用场景预先移植或设计更多抽象。
