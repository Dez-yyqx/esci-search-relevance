"""Qwen3 专用适配及可持久化 FAISS 索引。"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

TASK = 'Given a shopping query, retrieve products that satisfy the requested product type and attributes.'


class Encoder:
    def __init__(self, model, max_length=512, revision=None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model, revision=revision)
        self.model.max_seq_length = max_length
        self.qwen = 'qwen3' in model.lower()

    def encode(self, texts, query=False, batch=16):
        # Qwen 的查询加任务指令，商品端不加；归一化后内积等于余弦相似度。
        if query and self.qwen:
            texts = [f'Instruct: {TASK}\nQuery:{text}' for text in texts]
        return np.ascontiguousarray(self.model.encode(texts, batch_size=batch,
            normalize_embeddings=True, convert_to_numpy=True), dtype='float32')


class QwenReranker:
    def __init__(self, model='models/Qwen3-Reranker-0.6B', max_length=512):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side='left')
        self.model = AutoModelForCausalLM.from_pretrained(model,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32).to(self.device).eval()
        self.max_length = max_length
        # 保留官方系统提示和 assistant 后缀；仅截断中间正文，避免截掉评分位置。
        prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.prefix = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(suffix, add_special_tokens=False)
        self.yes = self.tokenizer.convert_tokens_to_ids('yes')
        self.no = self.tokenizer.convert_tokens_to_ids('no')
        if max_length <= len(self.prefix) + len(self.suffix):
            raise ValueError('max_length 太小')

    @torch.inference_mode()
    def predict(self, pairs, batch_size=4, **kwargs):
        scores = []
        for start in range(0, len(pairs), batch_size):
            texts = [f'<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {d}'
                     for q, d in pairs[start:start + batch_size]]
            body = self.tokenizer(texts, add_special_tokens=False, truncation=True,
                max_length=self.max_length - len(self.prefix) - len(self.suffix))['input_ids']
            inputs = self.tokenizer.pad({'input_ids': [self.prefix + ids + self.suffix for ids in body]},
                padding=True, return_tensors='pt').to(self.device)
            # 仅计算最后位置的词表 logits，避免 batch×length×vocab 的巨大中间张量。
            logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
            # 返回 log-odds，sigmoid(logit_yes-logit_no) 正好是 yes/no 二元概率。
            # 直接保存为 teacher_logit，兼容现有蒸馏代码，不要再次当概率取 logit。
            scores.extend((logits[:, self.yes] - logits[:, self.no]).float().cpu().tolist())
        return np.array(scores)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build(args):
    import faiss
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'metadata.json').exists():
        raise ValueError('索引已存在，请使用新目录，避免覆盖其他模型索引')
    frame = pd.read_parquet(args.products)
    if args.limit:
        frame = frame.head(args.limit)
    if frame.empty or frame.product_id.duplicated().any():
        raise ValueError('商品为空或 ID 重复')
    encoder = Encoder(args.model, args.max_length, args.revision)
    index = None
    # 分块编码并即时添加，避免额外保存全量向量矩阵。
    for start in range(0, len(frame), args.batch):
        vectors = encoder.encode(frame.text.iloc[start:start + args.batch].tolist(), batch=args.batch)
        if index is None:
            index = (faiss.IndexFlatIP(vectors.shape[1]) if args.kind == 'flat' else
                     faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT))
            if args.kind == 'hnsw':
                index.hnsw.efConstruction = 200
        index.add(vectors)
        if start % (args.batch * 100) == 0:
            print(f'indexed {index.ntotal}/{len(frame)}', flush=True)
    # 使用字节序列写文件，兼容部分 FAISS Windows 版本的中文路径限制。
    (out / 'index.faiss').write_bytes(faiss.serialize_index(index).tobytes())
    frame[['product_id', 'text']].to_parquet(out / 'products.parquet', index=False)
    metadata = dict(model=args.model, revision=args.revision, max_length=args.max_length,
                    kind=args.kind, rows=len(frame), dimension=index.d, task=TASK,
                    source_sha256=digest(args.products), limit=args.limit)
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


class SearchIndex:
    def __init__(self, directory, reranker=None, ef_search=128, reranker_backend='qwen3'):
        import faiss
        root = Path(directory)
        self.metadata = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
        self.index = faiss.deserialize_index(np.frombuffer((root / 'index.faiss').read_bytes(), dtype='uint8').copy())
        self.products = pd.read_parquet(root / 'products.parquet')
        if self.index.ntotal != len(self.products):
            raise ValueError('索引与商品表长度不一致')
        if hasattr(self.index, 'hnsw'):
            self.index.hnsw.efSearch = ef_search
        self.encoder = Encoder(self.metadata['model'], self.metadata['max_length'], self.metadata['revision'])
        if reranker and reranker_backend == 'crossencoder':
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(reranker, max_length=256)
        else:
            self.reranker = QwenReranker(reranker) if reranker else None

    def search(self, query, candidates=50, top_k=10):
        # 第一阶段：双塔 + FAISS 召回
        vectors = self.encoder.encode([query], query=True)
        scores, indices = self.index.search(vectors, min(candidates, self.index.ntotal))
        rows = self.products.iloc[indices[0]].to_dict('records')
        # 第二阶段：可选 CrossEncoder/Reranker 重排
        values = (self.reranker.predict([(query, r['text']) for r in rows],
                                       batch_size=4, activation_fn=torch.nn.Identity())
                  if self.reranker else scores[0])
        order = np.argsort(-values, kind='stable')[:top_k]
        return [dict(product_id=str(rows[i]['product_id']), score=float(values[i])) for i in order]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--products', default='data/processed/products.parquet')
    p.add_argument('--model', default='Qwen/Qwen3-Embedding-0.6B')
    p.add_argument('--revision', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--kind', choices=['flat', 'hnsw'], default='hnsw')
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--limit', type=int, default=0)
    build(p.parse_args())
