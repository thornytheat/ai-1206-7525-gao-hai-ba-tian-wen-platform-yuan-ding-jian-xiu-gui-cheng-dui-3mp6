> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 高海拔天文台圆顶检修规程对话检索与版本失效引擎 (`observatory_dome_rag`)

面向高海拔光学天文台运维工程师的多轮圆顶检修规程检索与核对系统，基于 Python 3.11 纯标准库实现。系统在检索打分前执行台站/圆顶/冷相机权限 ACL 前置裁剪与修订链时间窗门禁，确保未授权手册与作废镜面维护条文不参与评分、不进入候选池、不出现在检修核对单中。

## 核心子系统

- `dome_dialog_lexer`：多轮追问文本清洗（UTF-8 BOM、零宽字符、Emoji 剔除与 NFKC 归一化）、精确字符/UTF-8 字节偏移映射与望远镜圆顶槽位指代消解。
- `station_acl_pruner`：在稀疏/稠密打分前按台站、圆顶槽位、子系统、密级与临时许可窗口裁剪语料，支持 `config_hash` 联动缓存。
- `mirror_rev_resolver`：SOP 修订链有向图三色 DFS 消环、UTC 半开区间 `[effective_start, effective_end)` 生效裁决、重叠窗口冲突标记与作废/取代/撤销版本阻断。
- `optic_clause_fuser`：基于已裁剪有效子集的 BM25 稀疏检索与 64 维概念-哈希稠密余弦检索，通过尺度不变的 RRF 秩融合与 IPS 位置纠偏合并排序。
- `astro_ground_check`：逐句条文溯源与数值/单位一致性核验、温度缩放概率校准，以及基于对数和指数稳定的 Helmholtz 自由能分布外（OOD）拒答门控。
- `dome_edition_vault`：基于 SQLite WAL 与 `BEGIN IMMEDIATE` 乐观锁的版本发布、替代与撤销管理器，变更后刷新 `config_hash` 并即时失效下游缓存；不可写路径自动退化为内存模式。
- `shutter_cite_ledger`：SHA-256 链式引用与拒答审计台账，支持全链篡改校验及临时文件 `fsync + os.replace` 原子 JSON 导出。
- `astro_rag_eval`：离线检索与溯源评测器，安全处理 `EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS` 与 `ALL_NEGATIVE_BUCKET`。

## 快速运行

### 1. 运行全量单元测试（零第三方依赖）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 结构化子命令

```bash
# 多轮阿里主镜检修追问演示
PYTHONPATH=src python3 -m observatory_dome_rag.cli demo

# 脏输入、修订环、OOD 拒答与跨站越权隔离演练
PYTHONPATH=src python3 -m observatory_dome_rag.cli degraded

# 自定义单次问答
PYTHONPATH=src python3 -m observatory_dome_rag.cli ask \
  --station OBS-ALI-5100 \
  --role cryo_specialist \
  --query "主镜铝膜脱附后磁控溅射高真空要求是多少？"

# 版本台账查看与离线评测
PYTHONPATH=src python3 -m observatory_dome_rag.cli edition --action list
PYTHONPATH=src python3 -m observatory_dome_rag.cli eval
```

### 3. 启动 HTTP JSON 服务（默认端口 8000，Compose 映射 `20025:8000`）

```bash
PYTHONPATH=src python3 -m observatory_dome_rag.server --host 0.0.0.0 --port 8000
```

主要接口：

- `GET /healthz`：服务与 SQLite WAL 状态检查
- `GET /routes`：接口清单
- `GET /api/v1/editions`：查看当前规程版本列表与 `config_hash`
- `GET /api/v1/ledger/verify`：核验引用台账 SHA-256 哈希链完整性
- `POST /api/v1/dome/ask`：多轮对话检修核对单生成
- `POST /api/v1/editions/transition`：规程发布、替代与撤销（乐观锁版本控制）
- `POST /api/v1/ledger/export`：原子导出审计台账 JSON
- `POST /api/v1/eval/run`：运行离线检索与溯源评测

### 4. 容器构建与启动

```bash
docker compose up --build -d
curl -s http://127.0.0.1:20025/healthz
docker compose down --remove-orphans
```
