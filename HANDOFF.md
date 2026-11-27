# XRAG 检索评测项目 · 交接文档

> 生成时间：2026-11-27
> 用途：把当前 Claude Code 会话的进度交接给 DeepSeek Harness（或其他人/模型）继续。
> **新对话请先完整读一遍，再开始动手。**

---

## 1. 项目目标

复现 **XRAG**（DocAILab/XRAG，北航 ICDE 2026 的 RAG 组件基准框架），先跑出**可信的纯检索指标基线**，再做**中文数据集 + 消融实验**，最后写报告/README、上传 GitHub，作为求职项目。

当前阶段：环境已装通，官方示例已端到端跑通，正在解决「官方 CLI 测试集只剩 2 条」的问题，准备跑全量 72 条基线。

---

## 2. 环境（已装好，不要重装）

| 项 | 值 |
|---|---|
| 项目根目录 | `C:\Users\66069\Desktop\xrag-eval` |
| conda 环境 | `xrag`（Python 3.11.18） |
| Python 解释器 | `C:\Users\66069\anaconda3\envs\xrag\python.exe` |
| 命令行入口 | `C:\Users\66069\anaconda3\envs\xrag\Scripts\xrag-cli.exe` |
| 关键配置文件 | 项目根目录的 `config.toml` |

重装命令（万一环境坏了）：

```powershell
& C:\Users\66069\anaconda3\envs\xrag\python.exe -m pip install -e "C:\Users\66069\Desktop\xrag-eval" -i https://mirrors.aliyun.com/pypi/simple/
```

### 依赖版本（已被迫改过，别改回去）

- `litellm==1.53.1`：原 `1.48.10` 已被 PyPI 下架
- `openai==1.55.3`：`litellm 1.53.1` 要求 `openai>=1.54`
- `setuptools==80.9.0`：setuptools 84 移除了 `pkg_resources`，但 `llama-index-legacy` 仍依赖它

### 每次运行前

```powershell
Set-Location "C:\Users\66069\Desktop\xrag-eval"
$env:DEEPEVAL_TELEMETRY_OPT_OUT = "YES"
# 百炼 API Key 放在用户自己的环境变量里，不要写进 config.toml，也不要提交
# $env:DASHSCOPE_API_KEY = "sk-..."   # 已配置过则不用重复设置
```

> **重要**：`Config` 是从**当前工作目录**读 `config.toml` 的。不在项目根目录运行会读不到配置。

---

## 3. 配置现状（`config.toml`）

- LLM：百炼 OpenAI 兼容端点，`qwen-plus`
- Embedding：`text-embedding-v3`，`embed_batch_size = 10`（DashScope 单批上限 10）
- `base_url`：`https://dashscope.aliyuncs.com/compatible-mode/v1`
- `metrics`：纯检索指标 `["F1", "em", "mrr", "hit1", "hit10", "MAP", "NDCG", "DCG", "IDCG"]`
- `[open_rag] enabled = false`
- `postprocess_rerank` 默认仍是 `"long_context_reorder"`，**纯检索评测时必须 override 成 `none`**
- `config.toml` 里的 `api_key` 是占位符 `sk-*****`，运行时用 `--override` 传入真实 key

---

## 4. 已完成

- [x] conda 环境 `xrag` 安装完成，`xrag-cli` 可用，`pip check` 无冲突
- [x] 官方示例端到端跑通（n=2 冒烟）
- [x] 定位并修复「后处理器污染检索指标」问题：
  - `src/xrag/process/postprocess_rerank.py` 增加 `none` 分支，返回 `None`
  - `src/xrag/launcher/launch.py` 的 `build_query_engine` 过滤掉 `None` 后处理器
- [x] 确认本地数据加载做 **8:1:1 随机切分**，72 条示例只剩 2 条测试集
- [x] 创建 `eval_full.py` 骨架（TODO 1/2/3 待填）

### 冒烟结果（n=2，只作流程验证，不作结论）

其中一遍记录的指标：

| 指标 | 值 |
|---|---|
| MRR | 1.0 |
| Hit@1 | 1.0 |
| Hit@10 | 1.0 |
| MAP | 1.0 |
| NDCG | 1.0（默认后处理器） |
| F1 | 0.583 |
| EM | 0 |

关闭后处理器后，同一条件下 **NDCG 变为 0.9599**——证明默认的 `LongContextReorder` 确实改写了排序，纯检索评测不能带着它跑。

---

## 5. 两个必须知道的坑（面试可讲）

### 坑 1：官方 CLI 的本地数据集只有 2 条测试

`src/xrag/data/qa_loader.py` 的 `get_qa_dataset()` 对自定义 JSON 做 8:1:1 随机切分（约 146~177 行），`eval_cli` 只用 `test_data`。72 条 → 测试集 2 条，指标没有统计意义。

**对策**：自己写 `eval_full.py`，把 `train_data / valid_data / test_data` 合并，用全部 72 条评测。

### 坑 2：默认后处理器会污染 MRR / Hit@1 / NDCG

默认 `postprocess_rerank="long_context_reorder"`，会在检索后重排 `source_nodes`。检索指标算的是「检索器返回的顺序」，被后处理器重排后就不再是检索器的真实排序。

**对策**：纯检索评测时 `postprocess_rerank=none`，直接调 `retriever.retrieve(question)`，不经过 `RetrieverQueryEngine` 和任何后处理器。

---

## 6. 当前卡点：`eval_full.py`

文件位置：`C:\Users\66069\Desktop\xrag-eval\eval_full.py`

它已经 import 好了这些：

```python
from xrag.config import Config
from xrag.data.qa_loader import get_qa_dataset
from xrag.launcher.launch import build_index
from xrag.retrievers.retriever import get_retriver
from xrag.eval.evaluate_rag import evaluating, EvaluationResult
from xrag.eval.EvalModelAgent import EvalModelAgent
```

### TODO 1：`collect_rows(ds)`

把三个 split 合并：

```python
rows = []
for split in ("train_data", "valid_data", "test_data"):
    rows.extend(zip(
        ds[split]["question"],
        ds[split]["expected_answer"],
        ds[split]["golden_context"],
        ds[split]["golden_context_ids"],
    ))
return rows
```

**检查点**：`len(rows) == 72`。

### TODO 2：评测循环

```python
for question, answer, golden_context, golden_ids in rows:
    nodes = retriever.retrieve(question)
    ids = [n.node.metadata["id"] for n in nodes]
    ctx = [n.node.get_content() for n in nodes]

    er = evaluating(
        question,
        _ResponseAdapter(nodes),   # 只需要 .response 和 .source_nodes
        "",                        # 纯检索评测不需要生成答案
        ctx,
        ids,
        answer,
        golden_context,
        golden_ids,
        result.metrics,
        agent,
    )
    result.add(er)
    result.print_results()
```

要点：

- `ids` 的顺序 = 检索器返回的顺序，**不要**再经过 query engine 或后处理器
- `metadata["id"]` 是整数（`doc_{id}` 里的 id），`golden_context_ids` 是「整数组成的列表」，两者类型要对上
- `result.print_results()` 打印的是**累计平均值**（内部除以 `n`）
- 72 条逐条打印会很长，可以每 10 条打印一次，最后再打印一次

**检查点**：先打印第一条的 `ids` 和 `golden_ids`，确认里面确实有交集，再跑全量；最终 `n == 72`。

### TODO 3（可选）：保存每次结果

注意 `EvaluationResult.results` 是**累加和**，不是单条结果。要在 `result.add(er)` **之前**快照：

```python
per_query.append({
    "question": question,
    "retrieved_ids": ids,
    "golden_ids": golden_ids,
    "scores": dict(er.results),
})
```

最后保存：

```python
json.dump({
    "config": {
        "retriever": cfg.retriever,
        "top_k": ...,          # 对应检索器的 top_k 配置
        "chunk_size": cfg.chunk_size,
        "postprocess_rerank": "none",
    },
    "aggregate_sum": result.results,   # 累加和；平均值要自己除以 n
    "per_query": per_query,
}, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
```

文件名建议带参数，方便后面做对比表，例如：

```text
results/{retriever}-top{k}-chunk{c}-none.json
```

### 运行命令

```powershell
Set-Location "C:\Users\66069\Desktop\xrag-eval"
$env:DEEPEVAL_TELEMETRY_OPT_OUT = "YES"
& C:\Users\66069\anaconda3\envs\xrag\python.exe eval_full.py
```

---

## 7. 接下来的路线（按顺序）

1. **填完 `eval_full.py`，跑 72 条全量基线**，记录指标
2. **做中文数据集**：
   - 自建 50~100 条 QA，JSON 数组，每条字段：`question`、`answer`、`file_paths`、`source_text`
   - 同一个 `source_text` 会对应同一个文档 id；构造时确保问题和 `source_text` 真能对上
   - 自定义数据同样会被 8:1:1 切分，但 `eval_full.py` 合并全部，所以不影响全量评测
3. **处理中文 BM25 分词**：
   - `BM25Retriever.from_defaults` 默认分词对中文不友好
   - 需要给 `bm25_retriever()` 传 jieba 分词函数（`tokenizer=` 参数），或先只用 Vector 检索做基线
4. **消融实验**（每次只改一个变量）：
   - 检索器：`BM25` / `Vector` / `QueryFusion`（`cfg.retriever` 的合法值还有 `Custom`、`AutoMerging` 等）
   - `top_k`：5 / 10 / 20
   - `chunk_size`：256 / 512 / 1024
   - 后处理：`none` 为基准
5. **写报告 / README**：指标对比表、两个坑、中文适配结论
6. **上传 GitHub**，补简历里的项目链接

---

## 8. 关键文件与函数

| 文件 | 作用 |
|---|---|
| `src/xrag/config.py` | `Config` 单例，从**当前工作目录**读 `config.toml`，把 section 展平成属性 |
| `src/xrag/data/qa_loader.py` | `get_qa_dataset()`：自定义 JSON 加载 + 8:1:1 切分；`get_documents()`：每个唯一 `source_text` → `doc_{id}` |
| `src/xrag/index/index.py` | 建索引、持久化目录命名、`SentenceSplitter` 切块 |
| `src/xrag/retrievers/retriever.py` | `get_retriver()`：`BM25` / `Vector` / `Summary` / `Tree` / `Keyword` / `Custom` / `QueryFusion` / `AutoMerging` / `Recursive` / `SentenceWindow` |
| `src/xrag/eval/evaluate_rag.py` | `evaluating()` 计算检索指标（约 423 行）；`EvaluationResult`（约 58 行） |
| `src/xrag/process/postprocess_rerank.py` | `get_postprocessor()`，已支持 `none` |
| `src/xrag/launcher/launch.py` | `build_index()`、`build_query_engine()`、`eval_cli()` |

### `evaluating()` 的参数顺序

```python
evaluating(
    question,
    response,              # 需要有 .response 和 .source_nodes
    actual_response,       # 生成答案；纯检索传 ""
    retrieval_context,     # List[str]
    retrieval_ids,         # List[int]
    expected_answer,
    golden_context,        # List[str]
    golden_context_ids,    # List[List[int]]
    metrics,
    eval_agent,
)
```

### `Config` 读取方式

`Config` 在项目根目录运行时会读取 `config.toml`，并把 `[llm_settings]`、`[query_settings]` 等 section 的键展平成属性；`--override key=value` 支持扁平键和点号嵌套键，值会自动转类型。

---

## 9. 禁止事项

- 不要重装/升级依赖版本（会踩回 litellm、openai、setuptools 三个坑）
- 不要在项目根目录之外运行脚本（`Config` 读不到 `config.toml`）
- 不要把 API Key 写进 `config.toml`，不要提交到 GitHub
- 纯检索指标评测不要开启 `long_context_reorder`
- 不要把 8:1:1 切分后的 `test_data` 指标当最终结果（只有 2 条）

---

## 10. 新对话开场白（直接复制）

```text
我在做 XRAG 检索评测项目，项目目录是 C:\Users\66069\Desktop\xrag-eval，
当前进度和全部背景都写在项目根目录的 HANDOFF.md 里。请先完整读一遍，
然后帮我继续完成 eval_full.py 的 TODO 1 和 TODO 2，跑通 72 条全量检索基线。
不要重装环境，不要改依赖版本；运行前先 Set-Location 到项目根目录。
```
