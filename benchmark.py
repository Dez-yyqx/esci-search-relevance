"""HTTP 闭环压测：预热不计入结果；成功延迟、失败率和吞吐分开报告。"""
import argparse
import asyncio
import json
import platform
import time
from pathlib import Path
import httpx
import numpy as np

#压测步骤：读取查询 → 检查服务健康状态 → 预热 → 按固定并发发送请求 → 统计成功、失败和耗时 → 写入 JSON
async def run(args):
    queries = [q.strip() for q in Path(args.queries).read_text(encoding='utf-8').splitlines() if q.strip()]
    if not queries or min(args.requests, args.concurrency) < 1:
        raise ValueError('查询不能为空；请求数与并发必须为正')
    async with httpx.AsyncClient(timeout=args.timeout, limits=httpx.Limits(max_connections=args.concurrency)) as client:
        health = await client.get(args.url + '/health')
        health.raise_for_status()
        async def one(i):
            start = time.perf_counter()
            try:
                response = await client.post(args.url + '/search', json={
                    'query': queries[i % len(queries)], 'candidates': args.candidates, 'top_k': 10})
                response.raise_for_status()
                if not response.json()['results']:
                    raise ValueError('空结果')
                return (time.perf_counter() - start) * 1000, None
            except Exception as exc:
                return None, type(exc).__name__
        for i in range(args.warmup):
            _, error = await one(i)
            if error:
                raise RuntimeError('预热失败: ' + error)
        # 固定数量 worker，而不是一次创建数千个请求任务。
        counter = iter(range(args.requests))
        results = []
        async def worker():
            for i in counter:
                results.append(await one(i))
        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        elapsed = time.perf_counter() - start
    latencies = [lat for lat, error in results if error is None]
    errors = [error for _, error in results if error]
    report = dict(config=vars(args), server=health.json(), client_platform=platform.platform(),
        elapsed_seconds=elapsed, successes=len(latencies), failures=len(errors),
        error_rate=len(errors) / args.requests, successful_qps=len(latencies) / elapsed,
        latency_ms=dict(zip(['p50', 'p95', 'p99'], np.percentile(latencies, [50, 95, 99]).tolist())) if latencies else None,
        errors={e: errors.count(e) for e in set(errors)}, load_model='closed-loop')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8000')
    p.add_argument('--queries', required=True)
    p.add_argument('--requests', type=int, default=100)
    p.add_argument('--concurrency', type=int, default=1)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--candidates', type=int, default=50)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--out', default='reports/benchmark.json')
    asyncio.run(run(p.parse_args()))
