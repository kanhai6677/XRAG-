# 复盘：从零复现 XRAG 检索评测

> 写于 2026-11-28，项目主体完成、仓库已发布。
> 目的：把“做过什么、为什么这么做、哪里踩坑、面试怎么讲”沉淀成可回看的记录。

---

## 1. 一句话总结

在 XRAG（ICDE 2026 的 RAG 组件基准）的检索模块上，搭了一条**只测检索、可复现**的评测流水线：英文 72 题跑 9 组消融，中文 24 题做同构对照，最终把“切块、top_k、检索器、融合”四件事的边界量清楚，并留下一个可复现的负结果——**RRF 会放大退化检索器**。

## 2. 目标与边界

- **只测检索**：直接调 `retriever.retrieve()`，绕开 `query_engine` 的后处理（`LongContextReorder` 会改排序）和 LLM 合成（不可复现、有成本）。
- **为什么不用官方 CLI**：`eval_cli` 只遍历 `test_data`（8:1:1 后只剩 2 条），样本量不足以支撑任何结论。
- **可复现**：每组实验把配置 + 逐题明细落盘成 JSON，汇总表由 notebook 从 JSON 重算，不手抄数字。

## 3. 做了什么（四个阶段）

| 阶段 | 产出 | 关键动作 |
|---|---|---|
| 1. 打通链路 | `eval_full.py` 的 `collect_rows` + 评测循环 | 8:1:1 切分、逐题 `retrieve`、调 `evaluating`、累计 `EvaluationResult` |
| 2. 跑基线 | 72 题 BM25 基线 | 发现 `golden_context_ids` 是嵌套列表，指标全错 |
| 3. 做消融 | 切块 64/128/256、top_k 3/10/20、BM25/Vector/Hybrid | 一次只改一个变量，全部落盘 JSON |
| 4. 中文对照 + 发布 | 24 题中文集、REPORT/README/notebook/讲稿 | 发现零分并列与 RRF 放大效应，加 `--fusion-gate` |

## 4. 结果总表

英文（`examples/generated_qa.json`，72 题 / 24 篇 / 232 chunk）：

| 配置 | Hit@1 | Hit@3 | MRR | NDCG | F1 |
|---|---|---|---|---|---|
| BM25 / k=3 / chunk=128（基线） | **0.7361** | 0.9167 | **0.8171** | 0.8336 | 0.5764 |
| BM25 / k=3 / chunk=64 | 0.6806 | 0.9306 | 0.7940 | 0.8251 | 0.5880 |
| BM25 / k=3 / chunk=256 | 0.7083 | 0.8611 | 0.7755 | 0.7880 | 0.5116 |
| BM25 / k=10 | 0.7361 | 1.0000 | 0.8324 | 0.8197 | 0.2753 |
| BM25 / k=20 | 0.7361 | 1.0000 | 0.8324 | 0.7765 | 0.1751 |
| Vector / k=3 | 0.6944 | 0.9583 | 0.8148 | 0.8471 | 0.6065 |
| Vector / k=10 | 0.6944 | 1.0000 | 0.8219 | 0.8098 | 0.3295 |
| Hybrid（RRF）/ k=3 | **0.7500** | **0.9861** | **0.8588** | **0.8862** | **0.6366** |
| BM25 / skip doc_0（n=69） | 0.7246 | 0.9130 | 0.8092 | 0.8264 | 0.5749 |

中文（`examples/generated_qa_zh.json`，24 题 / 8 篇 / 17 chunk）：

| 配置 | Hit@1 | Hit@3 | MRR | NDCG | F1 |
|---|---|---|---|---|---|
| BM25（未分词） | 0.4167 | 0.6667 | 0.5208 | 0.5580 | 0.3750 |
| Vector | **0.9167** | 0.9583 | 0.9375 | 0.9355 | **0.6250** |
| Hybrid（无门槛） | 0.3750 | 0.6250 | 0.4931 | 0.5273 | 0.3681 |
| Hybrid-Gated | **0.9167** | 0.9583 | 0.9375 | 0.9355 | 0.6181 |

## 5. 五条结论（每条都要能讲出机制）

1. **切块是倒 U 形**：Hit@3 随块变小单调升（0.861 → 0.917 → 0.931），但 Hit@1 / MRR 在 128 见顶。块太大，答案句和噪声合并、BM25 长度归一化惩罚长块；块太小，答案被切碎、单块信息不足。128 是这份语料的甜点。
2. **top_k 只买覆盖率**：k 从 3 到 10，Hit@3 到 1.0、MRR +0.015，Hit@1 一动不动（排序没变）。跨 k 比较 NDCG/F1 无效。
3. **BM25 与 Vector 互补**：均值接近，但 21/72 道题结果互换。BM25 赢专有名词（CoVe、DeepEval-Context-Hallucination），Vector 赢符号与抽象问法（`↓`、limitations）。
4. **语料脏的影响有限**：删掉模板垃圾 doc_0，Hit@1 反降 1.15pt——它只白送 top-1，不解决覆盖率。真正的瓶颈是 PDF 表格/OCR 和同源文档导致的 IDF 区分度不足。
5. **中文上分词是决定性变量**：未分词 BM25 有 17/24 查询全零分、排序退化成固定并列，Hit@1 表面 0.4167（含 3 个并列运气）；Vector 0.9167。无门槛 RRF 反而 0.375，因为 `1/(60+rank)` 只认名次、退化排序仍拿满票；加“零分弃权”门槛后回到 0.9167。

## 6. 踩过的坑（按“现象 → 根因 → 修法”记）

| # | 现象 | 根因 | 修法 / 教训 |
|---|---|---|---|
| 1 | PyCharm “未为 desktop 配置解释器” | 把 `Desktop` 当项目打开 | 打开 `xrag-eval` 目录；解释器选“系统解释器”指向 env 的 `python.exe` |
| 2 | `ModuleNotFoundError: No module named 'eval_full'` | 在 `Desktop` 下运行，cwd 不在 `sys.path` | 先 `Set-Location` 项目根，确认 `.\eval_full.py` 存在 |
| 3 | `TypeError: Unknown option 'profiles_sample_rate'` | deepeval 的 telemetry 在 import 时初始化 sentry，版本不兼容 | 顶部设 `DEEPEVAL_TELEMETRY_OPT_OUT=YES`，**必须在所有 `xrag` import 之前**；不要升级依赖 |
| 4 | 指标全 0，F1 抛 `unhashable type: 'list'` | `golden_context_ids` 是 `[[12],[2]]`，把整列传给了只接受单题 `[int]` 的函数 | 逐题传 flat `golden_ids`；先打印类型再信指标 |
| 5 | Hit@1/MRR 偏高但结果不可信 | 只 import `query_engine` 会经过 `LongContextReorder` + LLM | 只调 retriever；排序类指标必须绕开后处理 |
| 6 | 对 `ids` 去重后 MRR 虚高 | 名次就是指标语义，重复 chunk 占位是真实代价 | 绝不去重；`[12,12,21]` 的真实 MRR 是 1/3 |
| 7 | `em` 恒为 0 | Em 要求检索列表与金标准列表完全相等 | 检索评测不报 em；这是指标误用，不是 bug |
| 8 | MAP 与 MRR 完全相等 | 每题只有 1 个金标准，MAP 退化为 1/首个命中排名 | 单金标准下只报 MRR；要 MAP 就得多金标准 |
| 9 | 改了参数却报 `unrecognized arguments` | 编辑器缓冲区没落盘，文件 mtime 没变 | 改完 `py_compile`；PyCharm 里 `File → Reload from Disk` |
| 10 | 结果已保存但没打印“核对”行 | 读回时访问 `meta["n"]`，而 n 在 `meta["summary"]` 里 | `KeyError` 不会静默，别猜“复制截断” |
| 11 | 文件名出现 `topNone` | `top_k` 映射表没包含新加的 `Hybrid-Gated` | 新增枚举值要同步所有映射表 |
| 12 | `git push` 报 `did not receive expected object` | 仓库是浅克隆，缺少远端没有的祖先对象 | `git fetch --unshallow upstream` 后再 push |
| 13 | `UnicodeEncodeError: 'ascii' codec ... position 8` | `DASHSCOPE_API_KEY` 被设成了含中文的 8 字符占位串 | 打印长度/非 ASCII 下标定位；key 只从环境变量读 |
| 14 | 中文 BM25 指标“还行”但排序固定 | `bm25s` 只按标点切，整句成 OOV，全零分并列 | 记录 top1 分数与零分查询占比；未分词 BM25 在中文上不可用 |
| 15 | 融合后指标比单路都差 | RRF 只认名次，退化排序仍拿满票 | 加“最高分为 0 则弃权”门槛；融合前先检查每路是否可信 |

## 7. 方法论收获

- **指标必须和分数一起看**：只看排序会掩盖“全零分并列”这种退化；评测脚本要落盘 `top1_score`、零分查询占比。
- **单变量原则**：一次只改一个配置，否则无法归因；报告里所有结论都写成“相对 baseline”。
- **随机性要固定**：`get_qa_dataset` 的 8:1:1 用 `random.shuffle` 但没有种子，逐题对比必须按 question 文本对齐。
- **负结果也是结果**：`Hybrid 0.375 < 两路单跑` 比“融合涨了 1 个点”更有信息量，它暴露了 RRF 的假设。
- **数据要自己造一遍**：中文 8 篇文档是手写的，才知道“改写问法”有多难、题目和原文像不像会怎样影响 BM25。
- **发布前做 fresh-clone 检查**：别人克隆后第一条命令能不能跑通，比本机指标更重要。

## 8. 面试可用的三个故事

**故事 A：可信基线**
“官方 CLI 只测 2 条，我绕开 `query_engine` 直接调 retriever，把 72 题全量跑通。第一版指标全 0，查下来是 `golden_context_ids` 是嵌套列表，传参层级错了；修完后基线 Hit@1 0.736、MRR 0.817。”

**故事 B：切块倒 U**
“我固定其他变量，只改 chunk_size：64 / 128 / 256。Hit@3 从 0.861 升到 0.931，但 Hit@1 和 MRR 在 128 见顶，256 两头都输——因为块太大答案句和噪声合并，BM25 的长度归一化还会惩罚长块。最后把 128 定为基线。”

**故事 C：RRF 放大退化检索器（最有价值）**
“中文没分词时 BM25 有 17/24 查询全零分，排序退化成固定并列。我直接做 RRF，Hit@1 从 0.9167 掉到 0.375——因为 RRF 只用名次、不用分数置信度，退化排序照样拿满票。加了‘最高分为 0 就弃权’的门槛才恢复。结论：融合不创造信息，只重组信息。”

## 9. 不足与下一步

- 评测集小（英文 72、中文 24），均值方差大；扩到几百题才有统计意义。
- 中文 BM25 只做了未分词版本；装 jieba 后做“分词前后”对照，是把结论补完整的最短路径。
- 只测检索，没有接生成质量；后续可用 LLM-as-judge 做“检索指标 vs 答案质量”的相关性。
- RRF 是等权融合，没有调权重；工业界会再加 rerank 或按分数归一化。

## 10. 如果重来，先做这 5 件事

1. 先写一个 3 条数据的小测试，确认 `evaluating` 的入参形状，再跑全量。
2. 评测脚本第一版就落盘逐题 JSON，别等结果丢了再补。
3. 跑任何指标前，先打印 `top1_score` 和前 3 个 id，确认不是并列垃圾。
4. 每改一个参数就 `py_compile` + 检查文件名时间戳，避免读旧结果。
5. Git 远端先 `--unshallow` 再 push；密钥只放环境变量。

## 11. 文件地图与常用命令

```
eval_full.py           评测入口（--retriever/--top-k/--chunk-size/--skip-doc/--fusion/--fusion-gate/--dataset）
analyze_misses.py      漏检归因（只读）
demo_retrieve.py       单题检索演示
make_report.ipynb      汇总表 + 三张图（读 results/*.json）
tools/gen_zh_qa.py     中文语料生成
results/*.json         13 组配置的 meta + 逐题明细
reports/               summary.md / summary.csv / 三张图
REPORT.md              完整实验报告
docs/INTERVIEW.md      3 分钟讲稿 + 追问
```

```powershell
Set-Location C:\Users\66069\Desktop\xrag-eval
$env:DEEPEVAL_TELEMETRY_OPT_OUT = "YES"

# 英文基线 / 消融
python eval_full.py
python eval_full.py --top-k 10
python eval_full.py --chunk-size 64
python eval_full.py --skip-doc 0
python eval_full.py --retriever Vector --top-k 3
python eval_full.py --fusion --top-k 3

# 中文三组
python eval_full.py --dataset zh_demo --dataset-path examples/generated_qa_zh.json
python eval_full.py --dataset zh_demo --dataset-path examples/generated_qa_zh.json --retriever Vector
python eval_full.py --dataset zh_demo --dataset-path examples/generated_qa_zh.json --fusion --fusion-gate
```
