# -*- coding: utf-8 -*-
"""单题检索演示：加载已持久化的索引，用 BM25 检索第一条题，打印 ids 和指标。"""
import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from xrag.config import Config
from xrag.data.qa_loader import get_qa_dataset
from xrag.launcher.launch import load_index, get_index_persist_dir
from xrag.retrievers.retriever import get_retriver
from xrag.eval.evaluate_rag import Mrr, Hit, MAP, NDCG, F1, Em

cfg = Config()
ds = get_qa_dataset(cfg.dataset, cfg.dataset_path)
rows = []
for s in ("train_data", "valid_data", "test_data"):
    rows.extend(zip(ds[s]["question"], ds[s]["expected_answer"],
                    ds[s]["golden_context"], ds[s]["golden_context_ids"]))

index, hsc = load_index(get_index_persist_dir(cfg))
retriever = get_retriver(cfg.retriever, index, hierarchical_storage_context=hsc, cfg=cfg)

q, a, gctx, gids = rows[0]
print("QUESTION:", q)
print("GOLDEN_IDS:", gids)
nodes = retriever.retrieve(q)
print("RETRIEVED:", len(nodes), "nodes")
ids = []
for i, n in enumerate(nodes, 1):
    mid = n.node.metadata.get("id")
    ids.append(mid)
    print(f"  #{i} id={mid!r} score={n.score:.4f} title={n.node.metadata.get('title')!r} "
          f"text={n.node.get_content()[:60]!r}")
print("IDS:", ids, [type(x).__name__ for x in ids])
print("OVERLAP:", sorted(set(ids) & set(gids)))
for name, f in [("hit1", lambda: Hit(ids[:1], gids)), ("hit10", lambda: Hit(ids[:10], gids)),
                ("mrr", lambda: Mrr(ids, gids)), ("MAP", lambda: MAP(ids, gids)),
                ("NDCG", lambda: NDCG(ids, gids)), ("F1", lambda: F1(ids, gids)),
                ("em", lambda: Em(ids, gids))]:
    try:
        print(f"  {name}: {f()}")
    except Exception as e:
        print(f"  {name}: ERR {type(e).__name__}: {e}")
