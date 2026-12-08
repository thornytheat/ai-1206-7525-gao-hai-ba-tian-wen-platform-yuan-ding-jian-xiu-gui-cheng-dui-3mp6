# 高海拔天文台圆顶检修规程对话检索与版本失效系统 规格契约 (`SPEC`)

## 1. 数据结构与接口契约

### 1.1 对话词法与偏移对齐 (`dome_dialog_lexer`)
- 输入：`raw_utterance: str`、历史对话列表 `history: Sequence[DialogTurn]`。
- 字符清洗规则：
  - 剔除 UTF-8 BOM (`\ufeff`)、零宽控制符 (`\u200b`, `\u200c`, `\u200d`, `\u2060`, `\u00ad`) 与 Emoji 象形符号。
  - 对剩余字符执行 `NFKC` 规范化，组合变音符并入前驱基字符。
- 偏移不变式：对任意输出 `SpanAlignedToken`，必须同时满足：
  - `raw_utterance[orig_char_start:orig_char_end] == orig_slice`
  - `raw_utterance.encode("utf-8")[orig_byte_start:orig_byte_end].decode("utf-8") == orig_slice`

### 1.2 台站权限前置裁剪 (`station_acl_pruner`)
- 密级偏序：`L1_PUBLIC (1) < L2_STATION_OPS (2) < L3_CRYO_OPTICS (3) < L4_SAFETY_OVERRIDE (4)`。
- 放行条件（满足任一）：
  1. 存在覆盖目标台站、圆顶槽位、子系统、所需密级且 `valid_from <= evaluated_at < valid_until`（UTC）的临时作业许可；
  2. 台站匹配、允许槽位包含目标槽位、工程师密级不低于文档所需密级且角色允许访问目标子系统。
- 缓存键：`config_hash :: engineer_fingerprint :: corpus_signature`。当 `config_hash` 变更时，`cache_epoch` 单调递增且旧缓存整体清空。

### 1.3 修订链解析与生效窗口 (`mirror_rev_resolver`)
- 有向图消环：依据 `supersedes_id` 与 `superseded_by_id` 构建有向图，执行三色 DFS；成环或自引用节点全部标记 `REVISION_CYCLE_DETECTED` 并阻断。
- 时间窗契约：所有时间字符串（含 `Z`、`+08:00` 或无偏移）统一转为 UTC；生效判断严格使用左闭右开半开区间 `[effective_start, effective_end)`，当 `effective_start >= effective_end` 时判定为 `INVALID_EFFECTIVE_WINDOW`。
- 状态阻断集合：`{"SUPERSEDED", "OBSOLETE", "REVOKED", "ARCHIVED"}` 以及被新版本取代的旧版节点一律禁止进入有效池。

### 1.4 稀疏-稠密融合检索 (`optic_clause_fuser`)
- 稀疏通路：仅基于前置裁剪与修订过滤后的有效条文子集计算 Okapi BM25（`k1=1.5`, `b=0.75`）。
- 稠密通路：构建 64 维 L2 归一化语义向量（前 8 维为天文台领域概念对数词频轴，后 56 维为带符号哈希投影）。
- 融合公式：
  $$\text{RRF}(d) = \left(\frac{w_{\text{bm25}}}{k_{\text{rrf}} + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k_{\text{rrf}} + \text{rank}_{\text{dense}}(d)}\right) \cdot \left(0.85 + 0.15 \cdot \frac{1}{\text{clip}(p_d, 0.15, 1.0)}\right)$$
  默认 `k_rrf = 60`。由于融合仅依赖单路名次，对任一通路原始分数乘以任意正常数 $\alpha > 0$ 不改变排序结果。

### 1.5 逐句溯源与 OOD 门控 (`astro_ground_check`)
- Helmholtz 自由能（数值稳定实现）：
  $$E(z; T) = -T \cdot \left(m + \log \sum_{i=1}^{K} \exp\left(\frac{z_i}{T} - m\right)\right), \quad m = \max_i \frac{z_i}{T}$$
  默认 `temperature = 1.15`，`ood_energy_threshold = -1.35`。容差验证要求相对 `float64` 稳定参考实现绝对误差 `< 1e-6`，且在 `±500` 极端 Logits 下不产生 `NaN` 或 `Inf`。
- 逐句核验：每句核对步骤需通过子词/领域词覆盖阈值（`>= 0.28`）及数字/量纲字面量一致性校验；若包含与引用条文冲突的数值（如将 `1.2e-4` 写为 `5.0e-2`），标记 `NUMERIC_UNIT_CONFLICT` 并剔除。
- 条文合用判定：证据按 `(sop_id, equipment_tag)` 聚成合用束。适用条件与限值分写在同一规程同一设备的不同条文时可以合并作为一句草稿的依据（引用多条 `cited_clause_ids`）；跨设备或跨规程拼接限值一律禁止。
- 量纲-数值双匹配：草稿中的限值（数值+单位）统一归一到 SI 量纲（压力、力矩、温度、温变速率、风速、长度、电压、漏率、比例等，支持 `18至22摄氏度` 区间与 `零下` 负值）。束内存在同量纲但数值不符的依据时标记 `NUMERIC_UNIT_CONFLICT`；束内根本不存在同量纲依据时标记 `LIMIT_BASIS_NOT_FOUND`，不得仅凭措辞相近放行。

### 1.6 离线评测与退化状态码 (`astro_rag_eval`)
- `EMPTY_RELEVANT_SET`：查询相关集合为空，不计入 Recall@k / NDCG@k / MRR 分母。
- `EMPTY_PREDICTIONS`：相关集合非空但系统未返回候选，记为 `0.0`。
- `ALL_NEGATIVE_BUCKET`：整组评测无任何正例标签，`metrics_valid = false`，避免 `0/0` 除零或虚高分数。

## 2. 持久化与原子导出约定
- SQLite 连接默认启用 `PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA busy_timeout=5000`。
- 写操作统一封装于 `BEGIN IMMEDIATE` 事务；规程替代与撤销校验 `WHERE sop_id = ? AND version_seq = ?`，受影响行数不为 1 时抛出 `StaleVersionError`（HTTP 409）。
- 台账链式摘要：`entry_hash = SHA256(canonical_json(payload_with_prev_hash))`，创世前置哈希为 64 个 `'0'`。
- 台账导出先写入同目录临时文件并调用 `flush()` 与 `os.fsync()`，再经 `os.replace()` 原子替换目标文件。
- 出单前重检：台账追加在 `BEGIN IMMEDIATE` 事务内执行 `pre_insert` 守卫，以事务内最新 `sop_editions` 快照重新裁决引用条文的生效状态；被并发撤回/取代的引用从清单与台账条目中同步剔除（全被剔除时记 `EVIDENCE_REVOKED_PRE_ISSUE` 拒答），条目落账使用出单时刻的 `config_hash`。
- 幂等重试：台账按 `(request_id, config_hash)` 去重。规程目录未变时，以原问答编号重试直接返回既有条目（`deduplicated=true`），不新增台账记录；`config_hash` 变化（规程已变）则视为新事件正常追加。
