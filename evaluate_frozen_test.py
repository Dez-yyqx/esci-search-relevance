"""固定验证集选出的方案，只评估，不训练、不选择测试集最优模型。"""
import json
from pathlib import Path
import pandas as pd
import torch

from experiment import Experiment, atomic_json, digest

assert torch.cuda.is_available(), "CUDA不可用，停止"
e = Experiment("config.json")

assert (e.data / "complete.json").is_file(), "缺少已有固定数据划分"
e.prepare()  # 校验已有数据文件，不重新抽样

protocol = {
    "split": "test",
    "selected_pipeline": "BM25 + Dense -> RRF -> pretrained CrossEncoder",
    "methods": ["bm25", "dense", "hybrid", "student"],
    "training": False,
    "selection_basis": "validation results; frozen before test evaluation",
    "config_sha256": digest(Path("config.json")),
    "data_sha256": {
        name: digest(e.data / f"{name}.parquet")
        for name in ["train", "val", "test", "products"]
    },
}

lock = e.root / "test_protocol.json"
if lock.exists():
    assert json.loads(lock.read_text()) == protocol, "测试协议已变更，停止"
else:
    # 防止误将已有测试结果当作首次留出评估。
    existing = e.root / "metrics/test"
    assert not (e.root / "summary_test.json").exists(), "已有测试汇总，先检查历史"
    assert not existing.exists() or not list(existing.glob("*.parquet")), \
        "已有测试指标，先检查历史"
    atomic_json(lock, protocol)

test = e.load("test")
train = e.load("train")
val = e.load("val")
products = e.load("products")

assert not set(test.query_key) & set(train.query_key), "训练/测试查询重叠"
assert not set(test.query_key) & set(val.query_key), "验证/测试查询重叠"
assert test.query_key.nunique() == e.c["eval_queries"] == 200
assert len(products) == e.c["corpus_size"] == 50000

print("TEST PROTOCOL OK", flush=True)
print("测试查询:", test.query_key.nunique(),
      "商品:", len(products), flush=True)

print("执行BM25 / Dense / RRF测试召回……", flush=True)
e.retrieve(e.model("retriever"), "base", ["test"])

for method in ["bm25", "dense", "hybrid"]:
    run = pd.read_parquet(e.root / f"retrieval/base/test_{method}.parquet")
    e.report_metric(method, "test", run)
    print("完成:", method, flush=True)

print("预训练CrossEncoder重排序……", flush=True)
candidates = e.candidate_frame("test")
scored = e.scored(
    e.model("student"), "student_test", candidates, teacher=False
)
e.report_metric("student", "test", scored)

# 防止混入其他历史模型结果。
names = {p.stem for p in (e.root / "metrics/test").glob("*.parquet")}
assert names == set(protocol["methods"]), f"出现额外测试指标: {names}"

e.summary("test")
summary = json.loads((e.root / "summary_test.json").read_text())
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print("FROZEN TEST FINISHED", flush=True)
