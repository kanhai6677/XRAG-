# -*- coding: utf-8 -*-
"""只看未召回的题：问题、golden 文档、BM25 实际返回了什么。

只读分析脚本，不改索引、不调生成 API。
"""
import os
import re

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from xrag.config import Config
from xrag.data.qa_loader import get_qa_dataset
from xrag.launcher.launch import build_index
from xrag.retrievers.retriever import get_retriver


def words(text):
    return set(re.findall(r"[A-Za-z0-9_]+", text.lower()))


def main():
    cfg = Config()
    ds = get_qa_dataset(cfg.dataset, cfg.dataset_path)
    index, hsc = build_index(ds["documents"])
    retriever = get_retriver(
        cfg.retriever, index, hierarchical_storage_context=hsc, cfg=cfg
    )

    rows = []
    for split in ("train_data", "valid_data", "test_data"):
        rows.extend(zip(
            ds[split]["question"],
            ds[split]["golden_context"],
            ds[split]["golden_context_ids"],
        ))

    docs = {d.metadata["id"]: d.text for d in ds["documents"]}
    misses = []

    for question, golden_context, golden_ids in rows:
        nodes = retriever.retrieve(question)
        ids = [n.node.metadata["id"] for n in nodes]
        if any(i in golden_ids for i in ids):
            continue
        misses.append((question, golden_ids, ids, nodes))

    print(f"未召回: {len(misses)} / {len(rows)}\n")

    for k, (question, golden_ids, ids, nodes) in enumerate(misses, 1):
        q_terms = words(question)
        gold_text = docs[golden_ids[0]]
        gold_overlap = q_terms & words(gold_text)
        print(f"===== 漏检 {k} =====")
        print("Q:", question)
        print("golden:", golden_ids, "| 文档字符数:", len(gold_text),
              "| 与问题共有词:", sorted(gold_overlap))
        print("返回:", [(i, round(n.score, 3)) for i, n in zip(ids, nodes)])
        print("golden 文档开头:", gold_text[:160].replace("\n", " "))
        top_text = nodes[0].node.get_content() if nodes else ""
        print("top1 文档开头:", top_text[:160].replace("\n", " "))
        print("top1 与问题共有词:", sorted(q_terms & words(top_text)))
        print()


if __name__ == "__main__":
    main()
