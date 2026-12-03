# Multi-Agent Research Workflow

一个可运行、可测试、可扩展的多 Agent 研究工作流。系统把研究请求拆成有依赖关系的 DAG，自动并发执行检索、文档读取和知识库查询，随后进行证据汇总、质量反思和结构化报告生成，并通过 WebSocket 实时推送每个 Agent 的状态。

## 功能

- **Planning Agent**：任务拆解、依赖分析、环路/缺失依赖校验
- **WebSearch Agent**：DuckDuckGo 零配置搜索，或 Tavily API 搜索
- **DocReader Agent**：读取本地 UTF-8 文本与网页，清洗并摘要
- **DataQuery Agent**：基于 SQLite FTS5 的本地知识库查询
- **Aggregator Agent**：多源信息合并、去重、保留来源
- **Reflection Agent**：覆盖度与来源质量检查，输出改进建议
- **Report Agent**：生成包含摘要、发现、来源和局限性的结构化报告
- **Agent 子图封装**：每个 Agent 都实现统一 `AgentNode` 接口，可独立测试/替换
- **DAG 编排**：就绪节点并发运行，依赖节点按序运行
- **实时进度**：WebSocket 推送 Agent 的运行、重试、完成和失败事件
- **稳定性**：超时、指数退避重试、并发限制、空结果与异常处理
- **交付**：完整测试、Dockerfile、Compose、健康检查与非 root 容器

## 工作流

```text
                       ┌─ WebSearch ──┐
Planning Agent ────────├─ DocReader ──┼─> Aggregator ─> Reflection ─> Report
                       └─ DataQuery ──┘         │             │
                         (按需创建、可并发)      └─────────────┘
```

Planner 只在请求包含相应输入时创建 `DocReader` 和 `DataQuery`。`Aggregator` 等待所有证据节点；`Report` 同时依赖汇总结果和质量检查结果。计划执行前会验证任务 ID、缺失依赖和环路。

## 快速开始

需要 Python 3.11+。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env  # macOS/Linux 使用 cp
uvicorn app.main:app --reload
```

打开 `http://localhost:8000/docs` 查看交互式 API 文档。不填写 LLM Key 时，系统使用确定性的离线摘要降级逻辑，便于本地开发和测试。

## 配置

复制 `.env.example` 为 `.env`：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_BASE_URL` | OpenAI API | 任意 OpenAI 兼容接口 |
| `LLM_API_KEY` | 空 | 空值启用离线降级 |
| `LLM_MODEL` | `gpt-4o-mini` | 模型名称 |
| `SEARCH_PROVIDER` | `duckduckgo` | `duckduckgo` 或 `tavily` |
| `TAVILY_API_KEY` | 空 | Tavily 模式必填 |
| `DATABASE_PATH` | `data/knowledge.db` | SQLite FTS5 数据库 |
| `AGENT_TIMEOUT_SECONDS` | `45` | 单节点超时 |
| `MAX_CONCURRENCY` | `4` | 最大并发 Agent 数 |
| `MAX_RETRIES` | `2` | 瞬时错误重试次数 |
| `REFLECTION_THRESHOLD` | `0.65` | 质量通过阈值 |

## API 示例

启动研究任务：

```bash
curl -X POST http://localhost:8000/v1/research \
  -H "Content-Type: application/json" \
  -d '{
    "query": "多 Agent 研究工作流如何提高可靠性？",
    "urls": ["https://example.com/article"],
    "documents": ["/app/data/notes.txt"],
    "knowledge_query": "agent retry and reflection",
    "max_results": 5
  }'
```

返回 `202` 和 `run_id`。查询状态：

```bash
curl http://localhost:8000/v1/research/{run_id}
```

监听实时事件：

```javascript
const ws = new WebSocket("ws://localhost:8000/v1/research/{run_id}/events");
ws.onmessage = event => console.log(JSON.parse(event.data));
```

典型事件：

```json
{
  "run_id": "...",
  "task_id": "web-search",
  "agent": "web_search",
  "status": "running",
  "message": "Search the web",
  "progress": 0.1,
  "attempt": 1,
  "timestamp": "2026-12-03T00:00:00Z"
}
```

## 知识库

知识库基于 SQLite FTS5。应用启动时自动建表，可从 Python 中写入：

```python
import asyncio
from app.services.knowledge import KnowledgeBase

async def seed():
    kb = KnowledgeBase("data/knowledge.db")
    await kb.initialize()
    await kb.add("Retry policy", "Transient failures use bounded exponential backoff.")

asyncio.run(seed())
```

## 测试

```bash
pytest
pytest --cov=app --cov-report=term-missing
```

测试覆盖规划 DAG、依赖关系、环路检测、独立 Agent 节点、空结果、超时重试、并发调度、端到端编排和 API 参数校验。外部搜索和模型在测试中均使用替身，不依赖网络或密钥。

## Docker

```bash
docker compose up --build
```

或：

```bash
docker build -t multi-agent-research-workflow .
docker run --rm -p 8000:8000 --env-file .env multi-agent-research-workflow
```

容器使用非 root 用户运行，并提供 `/health` 健康检查。

## 可靠性与边界情况

- 空搜索、空文档或空知识库命中会产生显式结果，不会静默丢失。
- 网络超时、连接错误和 HTTP 错误会按上限指数退避重试。
- Agent 总并发受信号量限制，避免突发请求耗尽资源。
- WebSocket 使用有界队列；慢客户端只丢弃最旧进度，不阻塞工作流。
- 非瞬时编程/数据错误立即失败，并在运行状态和事件流中保留错误。
- 报告始终携带来源和局限性；自动生成内容仍应以一手资料复核。

## 项目结构

```text
app/
  agents/          # 规划、研究、汇总、反思、报告节点
  services/        # LLM、搜索与 SQLite 知识库适配器
  main.py          # FastAPI 与 WebSocket
  runtime.py       # 后台运行与订阅管理
  workflow.py      # DAG 调度、并发、超时和重试
tests/             # 单元与端到端测试
```

## License

MIT
