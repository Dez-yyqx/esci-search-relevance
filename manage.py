"""不加载模型的 report/shrink 命令；报告数值直接引用输入JSON中的同一表格值。"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def numeric_leaves(obj, path=''):
    """保留全部数字字段，包括CI端点、种子摘要和原始延迟；不把bool当指标。"""
    if isinstance(obj,dict):
        for key,value in obj.items():
            yield from numeric_leaves(value,f'{path}.{key}' if path else str(key))
    elif isinstance(obj,list):
        for i,value in enumerate(obj):yield from numeric_leaves(value,f'{path}[{i}]')
    elif isinstance(obj,(int,float)) and not isinstance(obj,bool):
        yield path,repr(obj) if math.isfinite(obj) else '无有效数值'


def escape(s):return str(s).replace('|','\\|').replace('\n',' ')


def report(directory,output=None):
    root=Path(directory);summary_path=root/'summary_val.json';bench_path=root/'benchmark.json'
    if not summary_path.exists():raise ValueError(f'未找到 {summary_path}；请先完成实验，不会生成虚构指标')
    summary=load(summary_path);benchmark=load(bench_path) if bench_path.exists() else None
    # 表格和句式共用字符串字典；不在简历句式中重算、四舍五入或补造百分比。
    tables={'summary_val.json':dict(numeric_leaves(summary))}
    if benchmark is not None:tables['benchmark.json']=dict(numeric_leaves(benchmark))
    def val(source,path):return tables.get(source,{}).get(path,'未产出')
    def metric(name,field):return val('summary_val.json',f'metrics.{name}.{field}')
    def mean(kind):return val('summary_val.json',f'seed_summary.{kind}.ndcg_mean')
    lines=['# 实验结果报告','',f"评估范围：{escape(summary.get('scope','未记录'))}。数据集：{escape(summary.get('split','未记录'))}。",
        '', '数值原样来自下列表格。Recall/NDCG为0–1尺度，不自动转成百分比；不得将验证集结果称为独立测试或线上收益。',
        '区间是逐查询bootstrap；含零不应声称可靠提升。各种子结果全部保留，不挑最好种子。','']
    for filename,values in tables.items():
        file=root/filename
        lines += [f'## {filename}', '',f'输入SHA256：`{hashlib.sha256(file.read_bytes()).hexdigest()}`','',
                  '| JSON字段路径 | 数值 |','|---|---:|']
        lines.extend(f'| `{escape(path)}` | {value} |' for path,value in values.items())
        lines.append('')
    if benchmark is None:lines+=['**benchmark.json 缺失：尚未获得延迟结果，不能填写速度提升。**','']
    else:lines += [f"计时口径：{escape(benchmark.get('scope','未记录'))}；设备：{escape(benchmark.get('device','未记录'))}；GPU：{escape(benchmark.get('gpu','未记录'))}。",'']
    recall_sentence=(f"在上述固定评估范围内实现BM25、Dense及RRF混合召回；已标注E Recall@100分别为"
        f" {metric('bm25','recall100')}、{metric('dense','recall100')}、{metric('hybrid','recall100')}，"
        f"Hybrid减BM25的配对差值为 {val('summary_val.json','paired_differences.hybrid-bm25.recall100.delta')}。")
    negative_sentence=(f"使用同配置比较随机负例和已标注困难负例训练；跨种子平均NDCG@10分别为 {mean('random')} 和 {mean('hard')}，"
        f"种子标准差分别为 {val('summary_val.json','seed_summary.random.ndcg_std')} 和 {val('summary_val.json','seed_summary.hard.ndcg_std')}；"
        '负例仅来自当前查询已标注I，未将未知候选直接作为负例。')
    timings=[]
    if benchmark is not None:
        for s in benchmark.get('results',{}):
            a=val('benchmark.json',f'results.{s}.supervised.p95_ms')
            b=val('benchmark.json',f'results.{s}.distilled.p95_ms')
            timings.append(f'种子{s}的纯监督/蒸馏P95为 {a}/{b} ms')
    kd_sentence=(f"以同一预训练CrossEncoder为起点完成纯监督与蒸馏对照，跨种子平均NDCG@10分别为 {mean('supervised')} 和 {mean('distilled')}；"
        + ('；'.join(timings)+'。计时范围以报告为准，不能直接解释为线上延迟或蒸馏加速。' if timings else '延迟结果未产出。'))
    lines += ['## 三段简历句式（按结果如实使用）','']
    synthetic='synthetic' in str(summary.get('scope','')).lower()
    if synthetic:lines+=['**这是合成测试结果，以下仅用于校验报告生成，禁止用于简历或业务收益声明。**','']
    for sentence in [recall_sentence,negative_sentence,kd_sentence]:lines += [sentence,'']
    lines += ['出现“未产出”表示相应字段缺失，该句不完整，不应复制到简历。正负变化均原样展示，不自动把“变化”写成“提升”。','']
    target=Path(output) if output else root/'report.md'
    if target.suffix.lower()!='.md':raise ValueError('报告输出必须为.md，避免覆盖配置或结果JSON')
    if target.resolve() in {summary_path.resolve(),bench_path.resolve()}:raise ValueError('报告不能覆盖输入结果')
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text('\n'.join(lines),encoding='utf-8')
    print(f'报告已生成：{target}')
    return target


def required_products(config):
    """只读取原始examples，重现prepare的查询划分，计算保留全部标注商品所需下限。"""
    path=Path(config['raw_dir'])/'shopping_queries_dataset_examples.parquet'
    if not path.exists():return None
    import numpy as np
    import pandas as pd
    frame=pd.read_parquet(path)
    frame=frame[frame.product_locale.eq(config['locale'])].copy()
    if config['small_version_only']:frame=frame[frame.small_version.astype(bool)]
    frame['product_id']=frame.product_id.astype(str)
    frame['query_key']=frame['query'].str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
    test=frame[frame.split.eq('test')];train=frame[frame.split.eq('train')]
    train=train[~train.query_key.isin(set(test.query_key))]
    keys=np.array(sorted(train.query_key.unique()));np.random.default_rng(config['split_seed']).shuffle(keys)
    cut=max(1,int(len(keys)*config['validation_fraction']));vk=set(keys[:cut])
    val=train[train.query_key.isin(vk)];train=train[~train.query_key.isin(vk)]
    result=set()
    for frame,n in [(train,config['train_queries']),(val,config['eval_queries']),(test,config['eval_queries'])]:
        if n:
            keys=np.array(sorted(frame.query_key.unique()))
            selected=np.random.default_rng(config['split_seed']).choice(keys,min(n,len(keys)),replace=False)
            frame=frame[frame.query_key.isin(selected)]
        result.update(frame.product_id)
    return len(result)


def shrink(config_path,train_cap=300,corpus_cap=20000):
    source=Path(config_path);target=source.parent/'config.resume.json'
    if source.resolve()==target.resolve():raise ValueError('请以原config.json为输入，不对resume配置继续缩减')
    if train_cap<1 or corpus_cap<100:raise ValueError('train_cap必须为正，corpus_cap至少100')
    original=load(source);new=copy.deepcopy(original)
    new['seeds']=original['seeds'][:1]
    new['train_queries']=min(original['train_queries'],train_cap) if original['train_queries'] else train_cap
    lower=required_products(new)
    messages=[]
    if lower is None:
        messages.append('未找到原始examples，无法证明缩库后正例完整；保守保留原corpus_size。下载数据后可在新配置输出前重新缩库。')
    else:
        safe=max(corpus_cap,lower)
        new['corpus_size']=min(original['corpus_size'],safe) if original['corpus_size'] else safe
        if new['corpus_size']<lower:raise ValueError(f'原商品数也小于完整标注下限{lower}；拒绝输出会丢失标注的配置')
        messages.append(f'已计算全部选定train/val/test标注商品并集下限：{lower}；商品数不会低于此值。')
    new['run_dir']=str(Path(original['run_dir']).with_name(Path(original['run_dir']).name+'_resume'))
    if Path(new['run_dir']).exists():raise ValueError('缩减运行目录已存在；拒绝修改其协议，请先保留/归档已有实验')
    if target.exists() and load(target)!=new:raise ValueError('config.resume.json已存在且内容不同；请先归档该文件，拒绝静默覆盖')
    changes={k:{'from':original.get(k),'to':v} for k,v in new.items() if original.get(k)!=v}
    # 本命令唯一写操作。不会运行训练、创建run_dir或修改源配置。
    target.write_text(json.dumps(new,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(changes,ensure_ascii=False,indent=2))
    for message in messages:print(message)
    print(f'仅写入 {target}；评估查询数、模型、训练轮数、候选数保持不变。')
    print('这是独立的缩减实验，不是原训练检查点续训。单种子不支持跨种子稳健性结论。')
    print('不保证10元以内：教师验证集打分规模未减少；费用取决于实际小时单价、运行时间和存储/传输计费。')
    return target


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    r=sub.add_parser('report');r.add_argument('--config',default='config.json');r.add_argument('--run-dir');r.add_argument('--output')
    s=sub.add_parser('shrink');s.add_argument('--config',default='config.json');s.add_argument('--train-cap',type=int,default=300);s.add_argument('--corpus-cap',type=int,default=20000)
    args=parser.parse_args()
    if args.command=='report':report(args.run_dir or load(args.config)['run_dir'],args.output)
    else:shrink(args.config,args.train_cap,args.corpus_cap)


if __name__=='__main__':main()
