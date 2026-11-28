# RFC v2 草稿骨架：Tiered expert residency — per-layer slots, async upload, cost-gated promotion

> 状态：design draft（数据完备，等 #33235 维护者反馈后定发布时机）
> 定位：v1 RFC（#28248）与 PR ①（#33235）的演进设计文档。三个组件互相独立、可分阶段落地。
> 每个设计点都锚定讨论串的实测数据——无一来自推测。

---

## Summary（v1 → v2 的增量）

v1 = 单层 GPU 槽池 + 统一槽数 + 同步上传。v2 在三个轴上扩展，每轴独立可落地：

| 组件 | 一句话 | 数据依据 |
|---|---|---|
| **A. per-layer slots** | 槽位按层分配（`--mec-per-layer`/`--mec-whole`），均匀路由层走 host 路径 | DeepSeek L0-02 命中 ~20% vs L22+ 85-95%；`0,0,0` = +16.6% |
| **B. async upload** | 表与 expert 拷贝双缓冲化，错峰上传，带并发上限 | 双缓冲单独 2.09×（M1 Pro 实测）；upload 234.7s 反转案例 |
| **C. cost-gated promotion** | 换入决策用成本门控而非纯命中率：`p_e × bytes_saved − upload_cost > 0` | 29.4% 局部性 vs 7.7% 转化缺口；K3 top-p 剪枝付质量代价的对照 |

## 数据输入清单（全部为讨论串实测，锚点链接）

1. **分层命中率表**（TmDagger fork，DeepSeek-V4-Flash 双卡）：L0-L02 ≈ 20%（均匀随机）→ L03+ 68-95%——统一槽数结构性错误
2. **per-layer 干预实验**：`--mec-per-layer 0,0,0`（均匀层移回 CPU）10.07 → 11.74 t/s（+16.6%），dev0 拷贝/update 负载减半；手动重调仅 +0.06 → 均匀分配近天花板
3. **局部性-转化缺口**（nigelhutch，Kimi K2.5 NVMe 层）：连续 token 每层共享 2.355/8 = 29.4% 可复用，最小保留策略仅转化 7.7% 命中——promote-gate 的量化立论
4. **双缓冲 2.09× + upload 悬崖**（SurgeonTalus，M1 Pro 磁盘层）：staging/compute 重叠单独 2.09×；cache=96/threads=16 时 upload 234.7s（16 线程饱和统一内存布线）→ **并发上限是设计必须项**
5. **break-even 公式层级化**：GPU 层 h* = 1 − PCIe/RAM ≈ 91%（MichaelDietzel PCIe3 + 136 GB/s DDR4 实测闭合）；NVMe 层 h* ≈ 97%——每一层的可支撑槽数由该层带宽比决定
6. **剪枝对照**（mfethe1，Kimi K3）：top-p 剪枝"靠降质量而非去死重"（KL 0.135 才砍 15%）——驻留付带宽代价、质量无损，剪枝付质量代价；两条曲线并立 = 成本门控的完整参数面
7. **反例**（Dspark）：draft 模型缓存撞 RAM↔PCIe 上限不回本——负面结果钉死成本门控的必要性

## Design

### 组件 A：per-layer slots（低风险，吸收 TmDagger fork）

- 接口：`--mec-per-layer N0,N1,...|L:N|a`（`a` 跟随 `-mec` 动态值、`0` 禁用该层）+ `--mec-whole`（整层驻留，slot==id 免 remap 快路径）
- 预算：whole → 显式 per-layer → 动态层二分缩放（TmDagger 已实现并经 review approve）
- 遥测：per-tensor copy-volume/update-time 列（A 分支）驱动 recommend 引擎（doc 3.3 数学已审）
- **均匀层识别启发式**（doc 4.4）：`hit < 1.5 × base`（base = n_slots/n_expert）判均匀；`avg_whole < 0.8 × avg_off` 判走 host
- 主线路径：以 TmDagger 的 A/B PR 栈为基底（review 已 approve，3 comments 待转）

### 组件 B：async upload（中风险，需先解决跨队列顺序）

- 双缓冲设备表：两份 table 副本按 ubatch 轮换，写 N+1 读 N，消除每 ubatch 强制 sync
- expert miss 拷贝异步化 + **每设备并发上限**（SurgeonTalus 悬崖的直接对策；上限值按平台带宽自适应）
- 前置条件（be05844 教训）：Vulkan 的 async 写走独立 transfer 队列与 compute 无序——两条路径：①队列间 barrier/semaphore（动 backend 核心）②表读间接化（GPU 侧二级索引，多一次间接寻址）——**待定的 open question**
- 前置条件 2：确认上游新 `copy_input`/`callback_copy` 机制是否为挂载异步拷贝的正确接口

### 组件 C：cost-gated promotion（设计层，依赖 A/B 的遥测回路）

- 门控公式：`p_e × bytes_saved − upload_cost > 0`（JigSawPT 原案），回路闭环在实测 inter-token 时间
- 输入：per-layer 命中率（A 的遥测列）+ 专家大小 + 实测 PCIe/带宽成本
- 对比剪枝路线：K3 数据说明剪枝的质量代价不可控，驻留的成本代价可控可测——**v2 的门控只控驻留，不做剪枝**
- SSD/RAM 层接入：h* 公式作为每层的准入判据（NVMe 层 h*≈97% 意味着只有极热专家值得进 NVMe 缓存层）

## Validation plan

1. 正确性：96-case 矩阵扩展至 per-layer 配置矩阵（显式槽位组合 × cold/evict/hit/rebuild）
2. 数值验收：batch-1 KLD / top-1 flip（JigSawPT 标准）+ 语言 probe——**不用 perplexity**（batched 路径不跑 decode 机制）
3. 性能：双机（4090 + 桌面机 CUDA）A/B 交替 + 外部平台复测征集（RX 9070 Vulkan / M1 Pro 磁盘层 / 5090 Blackwell MMQ）
4. 门控验证：promote-gate 在 K3（高熵）与 Coder-Next（集中）两族上的自动配置 vs 手动调优对比

## Open questions

1. Vulkan transfer-queue 顺序：barrier 方案 vs 表读间接化——需 backend 侧评估
2. 上游 `callback_copy` 接口是否适合挂 per-layer/custom 拷贝策略（或保持池自管同步路径）
3. 与 TmDagger PR 栈的合并顺序（A 遥测 → B 旋钮 → 多卡基底）——等维护者对 #33235 与拆分顺序的表态
4. per-device flag（`-mec N0,N1,...` / `rail-mb`）在多卡分支的归属（TmDagger 帖子宣称与 B 分支实现存在 gap，已公开对齐）

## References

- v1 RFC：#28248（含 96-case 矩阵、4090 decode 数据集 +54%、四家族路由统计）
- PR ①：#33235（ggml 核心 + 测试）
- 原始需求：#20757（SurgeonTalus 磁盘层数据点、koren1712 slab、Helldez BigMoeOnEdge）
- TmDagger fork：layer-split-moe-telemetry 分支 + docs/layer-split-moe-telemetry.md
- nigelhutch：QES（Zenodo 22730031，NVMe 层 0.43 t/s 可行性 + 局部性数据）
