# 高海拔天文台圆顶检修规程对话检索与版本失效系统 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向高海拔光学天文台运维场景的多轮对话检索与规程版本失效控制引擎，采用 Python 3.11 纯标准库与 SQLite WAL 事务持久化，确保权限裁剪与作废条文阻断严格发生在检索打分之前。
- 目标场景：阿里、冷湖、高美古、南山等观测站运维工程师在圆顶快门锁止、主镜镀铝脱附、冷相机杜瓦回温与方位导轨润滑作业中，发起带指代与噪声的多轮规程追问并获取逐句可溯源核对单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `dome_dialog_lexer` | 多轮追问清洗、字符/字节偏移对齐与圆顶指代消解 | `CLI ask` / `POST /api/v1/dome/ask` | `src/observatory_dome_rag/dome_dialog_lexer/service.py` | `tests/test_dome_dialog_lexer.py` |
| `station_acl_pruner` | 检索打分前按台站/槽位/子系统/密级前置裁剪并维护配置缓存 | `DomeEditionVaultService` / `Pipeline` | `src/observatory_dome_rag/station_acl_pruner/service.py` | `tests/test_station_acl_pruner.py` |
| `mirror_rev_resolver` | 修订链有向图消环、UTC 半开区间生效判定与作废版本阻断 | `ObservatoryDomePipeline.ask` | `src/observatory_dome_rag/mirror_rev_resolver/service.py` | `tests/test_mirror_rev_resolver.py` |
| `optic_clause_fuser` | BM25 稀疏与稠密向量余弦相似度经 RRF 秩融合输出候选条文 | `ObservatoryDomePipeline.ask` | `src/observatory_dome_rag/optic_clause_fuser/service.py` | `tests/test_optic_clause_fuser.py` |
| `astro_ground_check` | 逐句引用核验、数值单位一致性检查与 Helmholtz 自由能 OOD 拒答 | `ObservatoryDomePipeline.ask` | `src/observatory_dome_rag/astro_ground_check/service.py` | `tests/test_astro_ground_check.py` |
| `dome_edition_vault` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁发版/替代/撤销并刷新 `config_hash` | `CLI edition` / `POST /api/v1/editions/transition` | `src/observatory_dome_rag/dome_edition_vault/service.py` | `tests/test_dome_edition_vault.py` |
| `shutter_cite_ledger` | SHA-256 链式引用审计台账与 `fsync + os.replace` 原子 JSON 导出 | `GET /api/v1/ledger/verify` / `POST /api/v1/ledger/export` | `src/observatory_dome_rag/shutter_cite_ledger/service.py` | `tests/test_shutter_cite_ledger.py` |
| `astro_rag_eval` | 离线 Recall@k、NDCG@k、MRR 与溯源覆盖率评测（含空集与全负桶防护） | `CLI eval` / `POST /api/v1/eval/run` | `src/observatory_dome_rag/astro_rag_eval/service.py` | `tests/test_astro_rag_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 修订链自引用或循环替代 | 拓扑遍历陷入死循环并漏放作废条文 | 先执行三色 DFS 检测并隔离全部成环版本节点 | `src/observatory_dome_rag/mirror_rev_resolver/service.py` | `tests/test_mirror_rev_resolver.py::TestMirrorRevResolver::test_revision_cycle_broken_and_quarantined` |
| 同族规程生效时间窗口重叠与边界切换 | 边界时刻错取旧版或并发多版同时生效 | 统一转换至 UTC 后按半开区间 `[start, end)` 判定，重叠区记录冲突并按版本号确定性择优 | `src/observatory_dome_rag/mirror_rev_resolver/service.py` | `tests/test_mirror_rev_resolver.py::TestMirrorRevResolver::test_half_open_boundary_and_overlap_conflict` |
| 规程替代或撤销并发写入 | 滞后请求无条件覆盖最新生效版本 | 在 SQLite `BEGIN IMMEDIATE` 事务内校验 `version_seq`，陈旧版本抛出冲突错误 | `src/observatory_dome_rag/dome_edition_vault/service.py` | `tests/test_dome_edition_vault.py::TestDomeEditionVault::test_stale_version_optimistic_lock_rejected` |
| 全角符号、BOM、零宽字符与 Emoji 混排 | NFKC 归一化后原文引用字符与字节偏移错位 | 在归一阶段同步维护每字符对应的原始字符与 UTF-8 字节区间映射表 | `src/observatory_dome_rag/dome_dialog_lexer/service.py` | `tests/test_dome_dialog_lexer.py::TestDomeDialogLexer::test_nfkc_bom_emoji_exact_char_and_byte_spans` |
| 稀疏与稠密两路检索分数尺度差异巨大 | BM25 原始分放大导致单路垄断融合排序 | 采用仅依赖名次的 RRF 倒数秩融合，并对极端尺度保持排序不变性 | `src/observatory_dome_rag/optic_clause_fuser/service.py` | `tests/test_optic_clause_fuser.py::TestOpticClauseFuser::test_rrf_invariant_to_bm25_scale` |
| 分布外提问或大绝对值 Logits | `exp` 数值溢出产生 `NaN` 或盲目高置信输出错误指南 | 使用减极大值稳定的 Helmholtz 自由能门限拒答与温度缩放校准 | `src/observatory_dome_rag/astro_ground_check/service.py` | `tests/test_astro_ground_check.py::TestAstroGroundCheck::test_helmholtz_stability_and_ood_abstention` |
| 空正样本、空预测与全负评测切片 | 评测计算触发 `0/0` 异常或虚高 100% 指标 | 显式区分 `EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS` 与 `ALL_NEGATIVE_BUCKET` 状态 | `src/observatory_dome_rag/astro_rag_eval/service.py` | `tests/test_astro_rag_eval.py::TestAstroRagEval::test_empty_relevant_and_empty_predictions_handled_without_zero_division` |
| 适用条件与限值分写于不同条文 | 逐条核验漏掉可用依据，跨设备拼接又给出错误限值 | 按 `(sop_id, equipment_tag)` 聚合合用束，束内条件+限值可合并引用，跨设备/跨规程禁止拼接 | `src/observatory_dome_rag/astro_ground_check/service.py` | `tests/test_astro_ground_check.py::TestClauseBundlingAndLimitBasis::test_split_condition_and_limit_combine_within_same_equipment` |
| 草稿限值仅有措辞相近的条文 | 量纲或数值不符的限值靠相似措辞蒙混通过 | 限值归一到 SI 量纲后要求同量纲且数值相符（含区间包含），否则 `LIMIT_BASIS_NOT_FOUND` / `NUMERIC_UNIT_CONFLICT` | `src/observatory_dome_rag/astro_ground_check/service.py` | `tests/test_astro_ground_check.py::TestClauseBundlingAndLimitBasis::test_missing_dimension_basis_not_passed_by_similar_wording` |
| 撤回/取代赶在出单前生效 | 已撤下条文仍进入清单与台账 | 台账追加事务内执行 `pre_insert` 守卫重检生效状态，同步剔除失效引用并改记 `EVIDENCE_REVOKED_PRE_ISSUE` | `src/observatory_dome_rag/pipeline.py`、`src/observatory_dome_rag/shutter_cite_ledger/service.py` | `tests/test_end_to_end.py::TestEndToEndObservatoryRag::test_concurrent_revocation_before_issuance_strips_citations` |
| 首回执未送达触发重试 | 同一问答重复落账污染台账 | 按 `(request_id, config_hash)` 幂等去重，规程未变重试返回原条目（`deduplicated=true`） | `src/observatory_dome_rag/shutter_cite_ledger/service.py` | `tests/test_shutter_cite_ledger.py::TestShutterCiteLedger::test_retry_same_request_and_config_appends_no_new_entry` |
| 规程发布或作废后缓存陈旧复用 | 下游权限裁剪与修订解析继续返回旧快照 | `dome_edition_vault` 每次提交重新计算 `config_hash` 并主动失效三处下游缓存 | `src/observatory_dome_rag/dome_edition_vault/service.py` | `tests/test_dome_edition_vault.py::TestDomeEditionVault::test_vault_mutation_rotates_hash_and_invalidates_caches` |

## 4. 核心一致性与工程不变式
- **权限前置隔离不变式**：`station_acl_pruner` 在 `optic_clause_fuser` 统计词频与逆文档频率前完成语料裁剪，未授权台站与高密级条文不参与打分。
- **版本单调与缓存联动不变式**：任何 `publish`、`supersede`、`revoke` 均在 `BEGIN IMMEDIATE` 事务中递增版本并更新 `config_hash`，随即清空 `station_acl_pruner`、`mirror_rev_resolver` 与 `shutter_cite_ledger` 的旧哈希缓存。
- **零作废引用不变式**：被标记为 `SUPERSEDED`、`OBSOLETE`、`REVOKED`、处于修订环或不在 `[effective_start, effective_end)` 窗口内的条文均在送入检索与核对生成前被阻断。
- **设备内合用不变式**：只有同一规程版本且同一 `equipment_tag` 的条文可合并为一句草稿的依据；草稿限值必须在合用束内找到量纲与数值都相符的条文依据，否则一律拒答，不允许措辞相近兜底。
- **出单原子性不变式**：清单签发与台账追加共用同一 `BEGIN IMMEDIATE` 事务快照重检引用有效性；`(request_id, config_hash)` 幂等键保证规程未变时的重试不产生新台账记录。
- **台账不可篡改与降级容错不变式**：引用与拒答记录通过 SHA-256 前置哈希串联；主数据库路径被阻断文件占用或不可写时自动切换为内存 SQLite 退化模式并保留诊断标志。

## 5. 当前范围与运行边界
- 本系统完全基于 Python 3.11 标准库离线运行，不依赖外部向量数据库、在线大模型接口或第三方分词组件。
- 当前语义稠密编码采用领域概念轴与确定性哈希随机投影构建，适用于固定规模台站规程库的离线与准在线精密检索；超大规模开放域语料库不在此项目目标范围内。
