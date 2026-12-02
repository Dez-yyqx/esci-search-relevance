"""极小合成数据端到端测试；仅验证执行链路，数值不得作为ESCI成绩。"""
import json
from pathlib import Path
import pandas as pd
from experiment import Experiment, parquet, atomic_json, digest

def main():
    c=json.loads(Path('config.json').read_text())
    c.update(run_dir='.integration/run',seeds=[42],epochs=1,batch_size=2,encode_batch_size=4,
        teacher_batch_size=2,top_k=100,chunk_size=2,benchmark_queries=2,benchmark_repeats=1)
    Path('.integration').mkdir(exist_ok=True)
    atomic_json('.integration/config.json',c);e=Experiment('.integration/config.json')
    products=pd.DataFrame({'product_id':['a','b','c','d'],'text':['black phone case','blue ink fountain pen','red shirt','white running shoes']})
    for split in ['train','val','test']:
        pairs=[]
        for i,(query,positive,negative) in enumerate([('protective phone case','a','b'),('ink writing pen','b','a')]):
            for pid,label in [(positive,'E'),(negative,'I')]:
                pairs.append(dict(query_id=f'{split}{i}',query_key=f'{split}{i}',query=query,product_id=pid,esci_label=label,text=products.set_index('product_id').loc[pid,'text']))
        parquet(e.data/f'{split}.parquet',pd.DataFrame(pairs))
    parquet(e.data/'products.parquet',products)
    atomic_json(e.data/'complete.json',{'scope':'SYNTHETIC INTEGRATION ONLY','files':{n:digest(e.data/f'{n}.parquet') for n in ['train','val','test','products']}})
    e.run();e.benchmark()
    # 再次调用应命中缓存和完成模型，不重新训练；用于验证恢复路径。
    e.run()
    print('INTEGRATION PASSED: synthetic data, not a quality experiment',flush=True)

if __name__=='__main__':main()
