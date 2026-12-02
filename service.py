"""环境变量 ESCI_INDEX 指定索引目录；模型仅在启动时加载一次。"""
import os
import time
import platform
import torch
from contextlib import asynccontextmanager
from threading import Lock
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator
from production import SearchIndex

lock = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.engine = SearchIndex(os.environ['ESCI_INDEX'], os.getenv('ESCI_RERANKER'),
                                  reranker_backend=os.getenv('ESCI_RERANKER_BACKEND','qwen3'))
    yield


app = FastAPI(lifespan=lifespan)


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    candidates: int = Field(default=50, ge=1, le=200)
    top_k: int = Field(default=10, ge=1, le=100)

    @model_validator(mode='after')
    def valid_k(self):
        if self.top_k > self.candidates:
            raise ValueError('top_k 不能超过 candidates')
        return self


@app.get('/health')
def health():
    return {'status': 'ok', 'index': app.state.engine.metadata,
            'reranker': os.getenv('ESCI_RERANKER'), 'inference_concurrency': 1,
            'hardware': platform.processor(), 'torch': torch.__version__,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'torch_threads': torch.get_num_threads(),
            'reranker_backend': os.getenv('ESCI_RERANKER_BACKEND','qwen3')}


@app.post('/search')
def search(request: Query):
    start = time.perf_counter()
    # 单推理锁避免 CPU 线程过量及 GPU 并发 OOM；客户端延迟包含等待。
    with lock:
        result = app.state.engine.search(request.query, request.candidates, request.top_k)
    return {'results': result, 'server_ms': (time.perf_counter() - start) * 1000}
