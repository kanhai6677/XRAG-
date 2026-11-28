# XRAG 检索评测复现：纯检索基线 + 组件消融

> 在 [XRAG](https://github.com/DocAILab/XRAG)（ICDE 2026 RAG 组件基准）的代码与数据上，搭一条**不依赖 LLM 生成**的检索评测流水线：固定题目集，只改一个组件，量化 Hit@K / MRR / NDCG 的变化。

## 为什么做这件事

XRAG 官方 CLI 对本地数据做 8:1:1 切分，测试集只剩 **2 条**，均值方差大到没法比较。另外 `query_engine.query()` 会经过后处理器（`LongContextReorder`）和 LLM 合成，排序被改写、结果不可复现、还产生 API 成本。

所以这里绕开生成链路，只调 `retriever.retrieve()`：

- 把 train / valid / test 合并成 **72 条**评测集；
- 用 `evaluating()` 里现成的检索指标，只保留纯检索项（不触发任何 LLM 调用）；
- 每组实验把配置和**逐题明细**落盘成 JSON，再由 notebook 汇总成表和图。

## 评测设置

| 项 | 值 |
|---|---|
| 数据集 | `examples/generated_qa.json`，24 篇文档 × 每篇 3 题 = 72 题 |
| 切分 | 8:1:1（`get_qa_dataset` 内部 `random.shuffle`，无种子） |
| 基线检索器 | BM25，`top_k=3` |
| 切块 | `SentenceSplitter`，`chunk_size=128`，`chunk_overlap=20` |
| 向量模型 | `text-embedding-v3`（仅 Vector 实验需要） |
| 指标 | Hit@1 / Hit@K / MRR / NDCG / F1 |

指标口径的两个坑（已在结果里规避）：

- `em` 要求“排序后的 id 列表完全相等”，检索评测中**结构性为 0**，不参与比较；
- 每题只有 1 个金标准文档，`MAP` 退化为 `1/首个命中排名`，因此 **`MAP ≡ MRR`**，不能当两个独立证据。

## 结果

脚本：`make_report.ipynb`（读 `results/*.json`，自动去重、出表、出图）

| corpus | skip | retriever | top_k | chunk_size | n | chunks | hit1 | hit10 | mrr | MAP | NDCG | F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | - | BM25 | 3 | 64 | 72 | 582 | 0.6806 | 0.9306 | 0.7940 | 0.7940 | 0.8251 | 0.5880 |
| raw | - | BM25 | 3 | **128** | 72 | 232 | **0.7361** | 0.9167 | **0.8171** | 0.8171 | **0.8336** | 0.5764 |
| raw | 0 | BM25 | 3 | 128 | 69 | 232 | 0.7246 | 0.9130 | 0.8092 | 0.8092 | 0.8264 | 0.5749 |
| raw | - | BM25 | 3 | 256 | 72 | 109 | 0.7083 | 0.8611 | 0.7755 | 0.7755 | 0.7880 | 0.5116 |
| raw | - | BM25 | 10 | 128 | 72 | 232 | 0.7361 | 1.0000 | 0.8324 | 0.8324 | 0.8197 | 0.2753 |
| raw | - | BM25 | 20 | 128 | 72 | 232 | 0.7361 | 1.0000 | 0.8324 | 0.8324 | 0.7765 | 0.1751 |
| raw | - | Vector | 3 | 128 | 72 | 232 | 0.6944 | 0.9583 | 0.8148 | 0.8148 | 0.8471 | 0.6065 |
| raw | - | Vector | 10 | 128 | 72 | 232 | 0.6944 | 1.0000 | 0.8219 | 0.8219 | 0.8098 | 0.3295 |
| raw | - | Hybrid | 3 | 128 | 72 | 232 | 0.7500 | 0.9861 | 0.8588 | 0.8588 | 0.8862 | 0.6366 |

### 1. 切块粒度是倒 U 形，128 是这份语料的最优区间

![chunk_size 曲线](reports/fig_chunk.png)

- Hit@3 随块变小单调上升（0.861 → 0.917 → 0.931）：块越小，同一篇文档的“触角”越多，越容易扫进前三——这是**覆盖率**；
- Hit@1 / MRR 在 128 见顶：块太碎时命中的是半句话碎片，BM25 分数虚高但排序不稳；
- 256 两头都输：候选块减半（109）+ 长度归一化惩罚长块，是唯一所有指标都最差的点。

### 2. top_k 只买覆盖率，不买精度

![top_k 曲线](reports/fig_topk.png)

k 从 3 到 10，Hit@3 从 0.917 到 1.0、MRR +0.015，但 **Hit@1 一点没动**——排序没变，只是多给了名额。NDCG / F1 随 k 下降是候选清单变长导致的**口径效应**，不是检索变差，跨 k 比较这两个数没有意义。

### 3. BM25 与 Vector 互补，不是替代关系

![BM25 vs Vector](reports/fig_retriever.png)

均值几乎持平（MRR 0.817 vs 0.815），但按 question 文本对齐后，**21/72 道题结果互换**：

- BM25 独赢 12 题：专有名词、论文标题、人名、指标名（CoVe、Ivan Stelmakh、DeepEval-Context-Hallucination…）；
- Vector 独赢 9 题：符号（`↓`）和抽象问法（limitations、challenges）。

这正是 hybrid 检索（BM25 + 向量融合）的直接动机。

把名额放宽到 k=10 后，覆盖率差距消失（两者 Hit@10 都是 1.0），**BM25 的排序优势重新显现**：MRR 0.8324 vs 0.8219。分布上，Vector 有 14 题把正确文档放在第 2 位（BM25 只有 9 题），即它的命中位置整体更靠后——语义召回“找得到”，但“排不准”。

### 3.1 RRF 融合：把互补变成指标

用 `1/(60+rank)` 对两路结果做 Reciprocal Rank Fusion（各取 10 条候选），融合后：

| Hybrid@3 | Hit@1 | Hit@3 | MRR | NDCG | F1 |
|---|---|---|---|---|---|
| 0.7500 | 0.9861 | 0.8588 | 0.8862 | 0.6366 |

- 相对 BM25：Hit@1 +1.4pt、MRR +4.2pt，逐题 +5 胜 / −4 负；
- 相对 Vector：Hit@1 +5.6pt、MRR +4.4pt，逐题 +10 胜 / −6 负；
- 排名分布 54 / 13 / 4 / 1（第 1 / 第 2 / 第 3 / 未召回），只剩 `RRFusion` 那 1 道架构图题仍零召回。

也有代价：融合输给纯 BM25 的 4 题，都是 BM25 原本排第 1、被向量候选“稀释”掉的。说明 RRF 是稳健但非最优的融合方式，权重/深度还有调优空间。

### 4. 语料脏的影响有限，但方向明确

删掉模板垃圾 `doc_0`（193 字符的“capital of France”示例）后，Hit@1 反而从 0.736 降到 0.725——它只白送了 3 道 top-1，对覆盖率几乎没贡献。真正的瓶颈是 PDF 表格/图注/OCR 文本，以及“23 页同属一篇论文”造成的 IDF 区分度不足。

## 中文数据集实验

英文实验里的 BM25 依赖空格分词，这个前提在中文上不成立。为了验证“结论是否只在英文成立”，另外自建了 8 篇中文技术短文（RAG / BM25 / 向量检索 / 倒排索引 / Transformer / 幻觉 / 提示工程 / 知识图谱），每篇 3 题、共 24 题，问法全部改写、不抄原文；其余设置与英文基线一致（`chunk=128`、`top_k=3`）。

| 指标 | BM25 | Vector | Hybrid（无门槛） | Hybrid（零分弃权） |
|---|---|---|---|---|
| Hit@1 | 0.4167 | **0.9167** | 0.3750 | 0.9167 |
| Hit@3 | 0.6667 | 0.9583 | 0.6250 | 0.9583 |
| MRR | 0.5208 | 0.9375 | 0.4931 | 0.9375 |
| NDCG | 0.5580 | 0.9355 | 0.5273 | 0.9355 |
| F1 | 0.3750 | 0.6250 | 0.3681 | 0.6181 |

**BM25 的 0.4167 是假的。** `bm25s` 只按标点切分，`倒排索引的结构由哪两部分组成？` 会变成一个查不到的 OOV token；24 条查询里有 **17 条所有文档得分都是 0.0**，排序退化成固定的并列顺序 `(7, 3, 2)`——金标准是 7 就“排第一”，与问题内容无关。10 个 Hit@1 拆开是：7 个靠 `RAG` / `BM25` / `Transformer` 这类英文缩写真匹配，3 个是并列顺序白捡的。这也是一个方法论提醒：**指标只看排序、不看分数，全零分并列时会输出虚高的数字**，评测脚本应同时记录 top1 分数与零分查询占比。

**Vector 把 Hit@1 从 0.4167 拉到 0.9167。** 中文语义相似度不依赖分词，这是 H1 后半段成立的直接证据。它漏掉的两题也很有代表性：`什么是多跳查询？` 的答案页写的是“多跳推理”，query 又太短；`向量检索的效果主要取决于什么？` 被讲“向量检索互补”的知识图谱页顶到第一，正确文档排第 2。

**RRF 在中文上先失败、再被修好。** 不加门槛直接融合，Hit@1 掉到 0.375，比两个单路都差：RRF 的 `1/(60+rank)` 只认排名、不认分数是否可信，BM25 的 17 条全零并列查询仍然拿到满票，`doc_7` 因此在 14/24 条里被顶到第一。加了“BM25 最高分为 0 就弃权”的门槛后，指标恢复到与 Vector 持平——但**没有超过** Vector。这说明融合本身不创造信息，只重组已有信息；当一路检索器退化时，融合不会自动降权，反而会放大它的任意先验。

## 复现

```powershell
Set-Location C:\Users\66069\Desktop\xrag-eval
conda activate xrag
pip install -e .            # 首次
$env:DEEPEVAL_TELEMETRY_OPT_OUT="YES"

# 基线（BM25 / top_k=3 / chunk=128）
python eval_full.py

# 消融：一次只改一个参数
python eval_full.py --top-k 10
python eval_full.py --top-k 20
python eval_full.py --skip-doc 0          # 剔除 doc_0 的 3 道题
python eval_full.py --chunk-size 64       # 会重建索引
python eval_full.py --chunk-size 256      # 会重建索引

# Vector 需要 embedding key（只从环境变量读，不写进 config.toml）
$env:DASHSCOPE_API_KEY="<your-key>"
python eval_full.py --retriever Vector --top-k 3
python eval_full.py --retriever Vector --top-k 10

# BM25 + Vector 的 RRF 融合（两路各取 10 条候选）
python eval_full.py --fusion --top-k 3

# 中文语料：8 篇自建文档 × 3 题 = 24 题
python eval_full.py --dataset zh_demo --dataset-path examples/generated_qa_zh.json
python eval_full.py --dataset zh_demo --dataset-path examples/generated_qa_zh.json --retriever Vector
python eval_full.py --dataset zh_demo --dataset-path examples/generated_qa_zh.json --fusion
```

每组结果落在 `results/raw_*.json`，然后用 `make_report.ipynb` 的 **Run All** 重新生成 `reports/summary.md` 和三张图。改 `chunk_size` 会新建索引目录并重新 embed（需要 key），改 `top_k` / 检索器则复用已有索引。

## 目录

```
eval_full.py            评测入口（--retriever / --top-k / --skip-doc / --chunk-size）
make_report.ipynb       结果汇总：总表 + 三张图
analyze_misses.py       漏检归因：返回 ids、分数、文本开头、共有词
demo_retrieve.py        单题检索演示（讲数据流用）
results/*.json          每组实验的 meta + 逐题明细
reports/                汇总表、CSV、图
```

## 已知局限

- **样本小**：72 题、单金标准，指标方差大；结论是“这份语料上的”，不是通用结论。
- **切分随机**：`get_qa_dataset` 的 shuffle 没有种子，题目顺序每次不同；汇总指标可比（集合不变），逐题对比必须按 question 文本对齐。
- **chunk_size 单位是 token**，而中文/表格密集文档的 token 与字符比例不同，换算需谨慎。
- **只评测检索**：没有覆盖生成质量；`F1` 在这里是“检索集合与金标准集合的重叠”，不是答案 F1。
- **单金标准**导致 MAP 与 MRR 等价，NDCG 的 IDCG 实现把重复命中全部前置，跨配置比较需知道这一点。
- **中文集是自建的 8 篇、24 题**，规模比英文集更小；中文 BM25 只做了“未分词”版本，环境未装 jieba，没有做分词前后的对照。
- 中文 Hybrid 的“零分弃权”门槛只在中文上生效（英文 BM25 每条查询都有非零分，门槛不会触发），所以英文 Hybrid 的结论不受影响。

## 后续

- Vector + `top_k=10` 的公平对照（补齐同 k 下的比较）；
- BM25 + Vector 融合（`QueryFusion` / RRF）验证互补性；
- 给中文 BM25 接 jieba 分词，量化“分词前后”的差距，并复测加权 RRF；
- 把生成质量（LLM-as-judge）接回来，和检索指标做相关性分析。

## 致谢

代码与数据来自 [DocAILab/XRAG](https://github.com/DocAILab/XRAG)（ICDE 2026）。本仓库只在其上做检索评测复现与消融，未修改上游核心实现。
