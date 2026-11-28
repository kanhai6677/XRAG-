# -*- coding: utf-8 -*-
"""全量检索评测入口（骨架）。

官方 xrag-cli 对本地数据做 8:1:1 切分，测试集只剩 2 条；
这个脚本合并三个 split，用全部 QA 评测检索指标。

你只需要填两个 TODO：
  1. collect_rows(): 合并 train / valid / test
  2. main() 里的评测循环

运行（在项目根目录，config.toml 所在）：
  $env:DEEPEVAL_TELEMETRY_OPT_OUT="YES"
  python eval_full.py
"""
import argparse
import json
import os
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
from xrag.config import Config
from xrag.data.qa_loader import get_qa_dataset
from xrag.launcher.launch import build_index
from xrag.retrievers.retriever import get_retriver
from xrag.eval.evaluate_rag import evaluating, EvaluationResult
from xrag.eval.EvalModelAgent import EvalModelAgent


class _ResponseAdapter:
    """evaluating() 需要 response.response 和 response.source_nodes。"""

    def __init__(self, nodes):
        self.response = ""          # 纯检索评测不需要生成答案
        self.source_nodes = nodes


def collect_rows(ds):
    """把 train / valid / test 三个 split 合并成一个列表。

    返回 [(question, answer, golden_context, golden_ids), ...]
    """
    rows = []
    for split in ("train_data", "valid_data", "test_data"):
        rows.extend(zip(
            ds[split]["question"],
            ds[split]["expected_answer"],
            ds[split]["golden_context"],
            ds[split]["golden_context_ids"],
        ))
    return rows


def rrf_fuse(node_lists, top_k, rrf_k=60):
    """Reciprocal Rank Fusion：把多路检索结果按 1/(k+rank) 累加后重排。

    同一 chunk 在不同路里出现会累加分数，因此"两路都排得靠前"的块胜出。
    """
    scores, store = {}, {}
    for nodes in node_lists:
        for rank, n in enumerate(nodes, 1):
            key = n.node.node_id
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            store[key] = n
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [store[k] for k in ranked]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-doc", type=int, nargs="*", default=[])
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--retriever", default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--fusion", action="store_true",
                        help="实验 E：BM25 + Vector 的 RRF 融合")
    parser.add_argument("--fusion-gate", action="store_true",
                        help="融合时若某一路最高分为 0 则让该路弃权（中文 BM25 用）")
    parser.add_argument("--dataset", default=None,
                        help="数据集名，决定索引目录，如 zh_demo")
    parser.add_argument("--dataset-path", default=None,
                        help="本地 QA json 路径")
    parser.add_argument("--debug-http", action="store_true",
                        help="打印含非 ASCII 字符的 HTTP 头名（不打印值），用于排查编码错误")
    args = parser.parse_args()

    cfg = Config()

    if args.dataset:
        cfg.dataset = args.dataset
    if args.dataset_path:
        cfg.dataset_path = args.dataset_path

    if args.debug_http:
        import httpx
        _orig_init = httpx.Headers.__init__

        def _init(self, headers=None, encoding=None):
            if isinstance(headers, dict):
                for hk, hv in headers.items():
                    if isinstance(hv, str) and any(ord(c) > 127 for c in hv):
                        first = next(i for i, c in enumerate(hv) if ord(c) > 127)
                        print(f"[HTTP] 非 ASCII 头: {hk} 值长={len(hv)} 首个位置={first} "
                              f"字符码点=U+{ord(hv[first]):04X}")
            return _orig_init(self, headers, encoding)

        httpx.Headers.__init__ = _init

        # build_index 内部会重新 Config()，这里顺带看看它实际拿到的 key
        import xrag.launcher.launch as _launch
        _orig_cfg_emb = _launch.configure_embedding_model

        def _wrap_emb(c):
            k = getattr(c, "embedding_api_key", None) or ""
            bad = [i for i, ch in enumerate(k) if not ch.isascii()]
            print(f"[debug] build_index 用的 key: 长度={len(k)} 非ASCII位置={bad[:3]}")
            return _orig_cfg_emb(c)

        _launch.configure_embedding_model = _wrap_emb

    # key 只从环境变量读，不写进 config.toml 和代码
    cfg.embedding_api_key = os.environ.get(
        "DASHSCOPE_API_KEY", cfg.embedding_api_key
    )

    # key 检查必须在读环境变量之后：httpx 要求 header 全 ASCII，
    # 复制 key 带进的中文/全角字符会触发 UnicodeEncodeError
    raw_key = cfg.embedding_api_key or ""
    bad = [(i, ch) for i, ch in enumerate(raw_key) if not ch.isascii()]
    print(f"[key检查] 长度={len(raw_key)} 非ASCII字符={len(bad)}"
          + (f" 首个位置={bad[0][0]}" if bad else ""))
    if bad:
        print("[key检查] 已剔除非 ASCII 字符（多半是复制时带进了中文或全角符号）")
        cfg.embedding_api_key = "".join(ch for ch in raw_key if ch.isascii())
    if len(cfg.embedding_api_key) < 20:
        print("[key检查] 警告：key 长度异常（真实 key 通常 40+ 字符），请检查环境变量")

    # 实验 C：只换检索器，索引、语料、题目都不动
    if args.retriever:
        cfg.retriever = args.retriever

    # 实验 B：只覆盖当前检索器的 top_k，索引和其它参数不动
    if args.top_k is not None:
        attr = {"BM25": "similarity_top_k_BM25",
                "Vector": "similarity_top_k_VECTOR"}.get(cfg.retriever)
        if attr is None:
            raise SystemExit(f"暂不支持覆盖 {cfg.retriever} 的 top_k")
        setattr(cfg, attr, args.top_k)

    # 实验 D：只换切块大小；目录名随之改变，会新建一份索引
    if args.chunk_size is not None:
        cfg.chunk_size = args.chunk_size

    ds = get_qa_dataset(cfg.dataset, cfg.dataset_path)
    rows = collect_rows(ds)
    print("评测条数:", len(rows))

    # 只从评测集里剔除指定文档的题，索引和 id 映射不动
    skip_doc_ids = set(args.skip_doc)
    if skip_doc_ids:
        before = len(rows)
        rows = [r for r in rows if not (set(r[3]) & skip_doc_ids)]
        print(f"剔除 doc {sorted(skip_doc_ids)}: {before} -> {len(rows)} 条")

    index, hsc = build_index(ds["documents"])

    if args.fusion:
        # 两路各取 cand 条候选（默认至少 10），再用 RRF 合并成最终 top_k
        cand = max(args.top_k or 3, 10)
        cfg.similarity_top_k_BM25 = cand
        cfg.similarity_top_k_VECTOR = cand
        bm25_r = get_retriver("BM25", index, hierarchical_storage_context=hsc, cfg=cfg)
        vec_r = get_retriver("Vector", index, hierarchical_storage_context=hsc, cfg=cfg)
        final_k = args.top_k or 3

        def retrieve(question):
            bm25_nodes = bm25_r.retrieve(question)
            vec_nodes = vec_r.retrieve(question)
            if args.fusion_gate and (
                not bm25_nodes or max(n.score for n in bm25_nodes) <= 0
            ):
                # 该路全零分 = 全是并列垃圾票，弃权，直接回退 Vector
                return vec_nodes[:final_k]
            return rrf_fuse([bm25_nodes, vec_nodes], final_k)

        # 带门槛的融合单独打标，避免和普通 Hybrid 在汇总表里被去重吞掉
        cfg.retriever = "Hybrid-Gated" if args.fusion_gate else "Hybrid"
    else:
        retriever = get_retriver(
            cfg.retriever, index, hierarchical_storage_context=hsc, cfg=cfg
        )
        retrieve = retriever.retrieve
    result = EvaluationResult(metrics=cfg.metrics)
    agent = EvalModelAgent(cfg)

    detail_records = []  # 每题明细，TODO 3 落盘用
    total = len(rows)

    for i, (question, answer, golden_context, golden_ids) in enumerate(rows, 1):
        nodes = retrieve(question)

        # 保持检索器原始顺序，重复的 id 也是有效信息，不要去重
        ids = [n.node.metadata["id"] for n in nodes]
        ctx = [n.node.get_content() for n in nodes]

        er = evaluating(
            question,
            _ResponseAdapter(nodes),
            "",  # actual_response：纯检索评测不用
            ctx,  # retrieval_context
            ids,  # retrieval_ids
            answer,  # expected_answer
            golden_context,
            golden_ids,  # 单题 flat list，如 [21]
            result.metrics,
            agent,
        )

        # 先快照，再累加；add() 之后这份单题结果就没人持有了
        detail_records.append({
            "question": question,
            "retrieved_ids": ids,
            "golden_ids": golden_ids,
            "metrics": dict(er.results),
        })

        result.add(er)

        if i % 10 == 0 or i == total:
            m = detail_records[-1]["metrics"]
            print(f"[{i}/{total}] 本题 hit1={m['hit1']:.2f} "
                  f"mrr={m['mrr']:.3f} ndcg={m['NDCG']:.3f}")

    print("-" * 40)
    result.print_results()
    print("错误记录条数:", sum(len(v) for v in result.errors.values()))

    # ---- TODO 3: 落盘，供后面做对比表 ----
    import datetime

    # 不同检索器的 top_k 配置项名字不同，先做个映射
    top_k_map = {
        "BM25": "similarity_top_k_BM25",
        "Vector": "similarity_top_k_VECTOR",
    }
    if cfg.retriever in ("Hybrid", "Hybrid-Gated"):
        top_k = args.top_k or 3
    else:
        top_k = getattr(cfg, top_k_map.get(cfg.retriever, ""), None)

    n = result.results.get("n", 0)
    summary = {
        "n": n,
        **{k: (v / n if n else 0.0)
           for k, v in result.results.items() if k != "n"},
    }

    # 语料标签：英文原始语料仍叫 raw，其它数据集用数据集名区分，避免汇总时串行
    corpus_tag = "raw" if cfg.dataset == "hotpot_qa" else cfg.dataset

    payload = {
        "meta": {
            "corpus": corpus_tag,  # 删掉 doc_0 之后改成 "clean"
            "skip_doc_ids": sorted(skip_doc_ids),
            "dataset": cfg.dataset,
            "dataset_path": cfg.dataset_path,
            "retriever": cfg.retriever,
            "top_k": top_k,
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "split_type": cfg.split_type,
            "embeddings": cfg.embeddings,
            "corpus_docs": len(ds["documents"]),
            "corpus_chunks": len(index.docstore.docs),
            "metrics": list(cfg.metrics),
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "summary": summary,
        },
        "rows": detail_records,
    }

    os.makedirs("results", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    skip_tag = "".join(f"_skip{d}" for d in sorted(skip_doc_ids))
    out_path = (f"results/{corpus_tag}{skip_tag}_{cfg.retriever}_top{top_k}"
                f"_chunk{cfg.chunk_size}_{stamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
    print("已保存:", out_path)

    # 写出去再读回来核对一遍
    with open(out_path, encoding="utf-8") as f:
        back = json.load(f)
    print("核对: rows =", len(back["rows"]),
          "| meta.n =", back["meta"]["summary"]["n"],
          "| hit1 =", round(back["meta"]["summary"]["hit1"], 4))


if __name__ == "__main__":
    main()
