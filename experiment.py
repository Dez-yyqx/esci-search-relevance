"""ESCI 单机 CPU/GPU 可恢复实验。默认不触碰 test 评估；所有文件写入独立 run_dir。

公平对照的原则：数据/候选固定；同组初始化、随机种子、batch、学习率与轮数一致。
只允许已标注 I 作负例；未标注检索结果只在评估中按零收益处理并报告覆盖率。
"""
import os
import sys
# 管理命令只处理文件，避免为report/shrink初始化torch或下载模型。
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1] in ['report','shrink']:
    from manage import main as manage_main
    manage_main()
    raise SystemExit(0)
os.environ.setdefault('USE_TF', '0')
import argparse, gc, hashlib, json, random, re, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import faiss
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from huggingface_hub import snapshot_download
from production import QwenReranker, TASK

GAIN={'E':1.,'S':.1,'C':.01,'I':0.}
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)

def parquet(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.parquet');frame.to_parquet(temp,index=False);temp.replace(path)

def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark=False

def release():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def sync():
    if DEVICE=='cuda':torch.cuda.synchronize()

def words(s):return re.findall(r'[a-z0-9]+',str(s).lower())

class SparseBM25:
    """CSR倒排权重矩阵。每个查询只访问出现的词，不用 Python 遍历全部商品文本。"""
    def __init__(self,texts):
        from collections import Counter
        vocabulary={};rows=[];cols=[];counts=[];lengths=[]
        for i,text in enumerate(texts):
            bag=Counter(words(text));lengths.append(sum(bag.values()))
            for term,count in bag.items():
                j=vocabulary.setdefault(term,len(vocabulary));rows.append(i);cols.append(j);counts.append(count)
        n=len(texts);dl=np.asarray(lengths);avg=max(float(dl.mean()),1)
        matrix=sp.csr_matrix((np.asarray(counts,dtype=np.float32),(rows,cols)),shape=(n,len(vocabulary)))
        df=np.bincount(matrix.indices,minlength=len(vocabulary))
        idf=np.log(1+(n-df+.5)/(df+.5))
        normalization=1.5*(1-.75+.75*dl/avg)
        rowids=np.repeat(np.arange(n),np.diff(matrix.indptr))
        matrix.data=(idf[matrix.indices]*matrix.data*2.5/(matrix.data+normalization[rowids])).astype('float32')
        self.matrix=matrix.tocsc();self.vocabulary=vocabulary
    def search(self,query,k):
        indices=[self.vocabulary[w] for w in words(query) if w in self.vocabulary]
        scores=np.asarray(self.matrix[:,indices].sum(axis=1)).ravel() if indices else np.zeros(self.matrix.shape[0])
        return np.argsort(-scores,kind='stable')[:k]

def rrf(a,b,k):
    scores={}
    for ranking in [a,b]:
        for rank,idx in enumerate(ranking,1):scores[idx]=scores.get(idx,0)+1/(60+rank)
    return sorted(scores,key=lambda i:(-scores[i],i))[:k]

def dcg(values,k=10):
    x=np.asarray(values,dtype=float)[:k];return float((x/np.log2(np.arange(len(x))+2)).sum())

def evaluate(labels,run):
    if run.duplicated(['query_id','product_id']).any():raise ValueError('duplicate candidates')
    grouped={q:g.sort_values('score',ascending=False,kind='stable') for q,g in run.groupby('query_id')}
    if set(grouped)!=set(labels.query_id):raise ValueError('evaluation query mismatch')
    rows=[]
    for q,g in labels.groupby('query_id'):
        truth=dict(zip(g.product_id,g.esci_label));ids=grouped[q].product_id.tolist()
        positive={p for p,l in truth.items() if l=='E'};ideal=dcg(sorted([GAIN[l] for l in truth.values()],reverse=True))
        rows.append(dict(query_id=q,recall100=len(set(ids[:100])&positive)/len(positive) if positive else np.nan,
            ndcg10=dcg([GAIN.get(truth.get(p),0) for p in ids])/ideal if ideal else np.nan,
            unjudged_top10=float(np.mean([p not in truth for p in ids[:10]]))))
    return pd.DataFrame(rows)

class Experiment:
    def __init__(self,config):
        self.c=json.loads(Path(config).read_text(encoding='utf-8'));self.root=Path(self.c['run_dir'])
        if self.c['top_k']!=100:raise ValueError('当前受控协议固定Top-100；改变候选数需同步修改评估协议')
        if not self.c['seeds'] or len(set(self.c['seeds']))!=len(self.c['seeds']):raise ValueError('seeds不能为空或重复')
        if any(self.c[k]<1 for k in ['batch_size','teacher_batch_size','encode_batch_size','chunk_size','epochs']):raise ValueError('batch/chunk/epochs必须为正')
        if self.c['temperature']<=0 or not 0<=self.c['kd_weight']<=1:raise ValueError('invalid distillation settings')
        self.root.mkdir(parents=True,exist_ok=True)
        lock=self.root/'config.lock.json'
        if lock.exists() and json.loads(lock.read_text(encoding='utf-8'))!=self.c:raise ValueError('配置变更必须换 run_dir')
        atomic_json(lock,self.c)
        self.data=self.root/'data';self.models=self.root/'models'
    def model(self, role):
        # 本地模型以文件内容指纹锁定；远程模型沿用原来的commit锁定。
        local = Path(self.c[role]).expanduser()
        if local.is_dir():
            local = local.resolve()
            files = sorted(
                p for p in local.rglob("*")
                if p.is_file()
                and ".cache" not in p.relative_to(local).parts
                and p.suffix in {".json", ".safetensors", ".bin", ".txt", ".model", ".py"}
            )
            if not (local / "config.json").is_file():
                raise ValueError(f"本地模型缺少config.json: {local}")
            fingerprint = {
                p.relative_to(local).as_posix(): digest(p) for p in files
            }
            record = {
                "model": str(local),
                "source": "local",
                "files_sha256": fingerprint,
            }
            lock = self.root / f"{role}.revision.json"
            if lock.exists():
                previous = json.loads(lock.read_text(encoding="utf-8"))
                if previous != record:
                    raise ValueError(
                        f"{role}模型内容或路径发生变化，请使用新的run_dir"
                    )
            else:
                atomic_json(lock, record)
            return str(local)

        # 拼错的本地路径应直接报错，不能当作Hub仓库名。
        if local.is_absolute() or self.c[role].startswith(("models/", "./", "../")):
            raise FileNotFoundError(f"本地模型目录不存在: {local}")

        lock = self.root / f"{role}.revision.json"
        meta = json.loads(lock.read_text(encoding="utf-8")) if lock.exists() else None
        revision = meta["commit"] if meta else self.c.get("revisions", {}).get(role)
        path = snapshot_download(
            self.c[role], revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py"]
        )
        atomic_json(lock, {"model": self.c[role], "commit": Path(path).name})
        return path
    def load(self,name):return pd.read_parquet(self.data/f'{name}.parquet')
    def prepare(self):
        marker=self.data/'complete.json'
        if marker.exists():
            meta=json.loads(marker.read_text(encoding='utf-8'))
            for name,expected in meta['files'].items():
                if digest(self.data/f'{name}.parquet')!=expected:raise ValueError(f'prepared data changed: {name}')
            return
        raw=Path(self.c['raw_dir']);expath=raw/'shopping_queries_dataset_examples.parquet';ppath=raw/'shopping_queries_dataset_products.parquet'
        ex=pd.read_parquet(expath);p=pd.read_parquet(ppath)
        ex=ex[ex.product_locale.eq(self.c['locale'])].copy();p=p[p.product_locale.eq(self.c['locale'])].copy()
        if self.c['small_version_only']:ex=ex[ex.small_version.astype(bool)]
        ex['query_id']=ex.query_id.astype(str);ex['product_id']=ex.product_id.astype(str);p['product_id']=p.product_id.astype(str)
        ex['esci_label']=ex.esci_label.str.upper();assert set(ex.esci_label)<=set(GAIN)
        ex['query_key']=ex['query'].str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
        test=ex[ex.split.eq('test')];tr=ex[ex.split.eq('train')]
        tr=tr[~tr.query_key.isin(set(test.query_key))]
        keys=np.array(sorted(tr.query_key.unique()));rng=np.random.default_rng(self.c['split_seed']);rng.shuffle(keys)
        cut=max(1,int(len(keys)*self.c['validation_fraction']));vk=set(keys[:cut])
        val=tr[tr.query_key.isin(vk)];tr=tr[~tr.query_key.isin(vk)]
        def sample(f,n):
            if not n:return f.copy()
            ks=np.array(sorted(f.query_key.unique()));chosen=np.random.default_rng(self.c['split_seed']).choice(ks,min(n,len(ks)),replace=False)
            return f[f.query_key.isin(chosen)].copy()
        frames={'train':sample(tr,self.c['train_queries']),'val':sample(val,self.c['eval_queries']),'test':sample(test,self.c['eval_queries'])}
        required=set().union(*(set(f.product_id) for f in frames.values()))
        n=self.c['corpus_size']
        if n:
            if n<len(required):raise ValueError(f'corpus_size must be >= {len(required)} to retain all judged products; or set 0 for full corpus')
            extra=p[~p.product_id.isin(required)].sample(min(n-len(required),len(p)-len(required)),random_state=self.c['split_seed'])
            p=pd.concat([p[p.product_id.isin(required)],extra])
        fields=['product_title','product_brand','product_color','product_bullet_point','product_description']
        p['text']=p[fields].fillna('').astype(str).agg(' [SEP] '.join,axis=1)
        tok=AutoTokenizer.from_pretrained(self.model('retriever'))
        def clipped(values,limit):
            out=[]
            for start in range(0,len(values),1024):
                ids=tok(values[start:start+1024],truncation=True,max_length=limit,add_special_tokens=False)['input_ids']
                out.extend(tok.batch_decode(ids,skip_special_tokens=True))
            return out
        p=p[['product_id','text']].drop_duplicates('product_id').sort_values('product_id').reset_index(drop=True)
        p['text']=clipped(p.text.tolist(),self.c['text_tokens']);parquet(self.data/'products.parquet',p)
        for name,f in frames.items():
            f['query']=clipped(f['query'].tolist(),self.c['query_tokens'])
            f=f[['query_id','query_key','query','product_id','esci_label']].merge(p,on='product_id',validate='many_to_one')
            if f.groupby(['query_id','product_id']).esci_label.nunique().max()>1:raise ValueError('conflicting labels')
            f=f.drop_duplicates(['query_id','product_id']).sort_values(['query_id','product_id']).reset_index(drop=True)
            parquet(self.data/f'{name}.parquet',f)
        assert not set(self.load('train').query_key)&set(self.load('val').query_key)
        atomic_json(marker,{'raw_sha256':{str(expath):digest(expath),str(ppath):digest(ppath)},
            'files':{n:digest(self.data/f'{n}.parquet') for n in ['train','val','test','products']},
            'scope':'full locale corpus' if not n else 'sampled corpus including selected train/val/test judged products; do not claim full-corpus scores'})
    def retrieve(self,model_path,name,splits):
        target=self.root/'retrieval'/name;target.mkdir(parents=True,exist_ok=True)
        pending=[s for s in splits if not (target/f'{s}.parquet').exists()]
        if not pending:return
        products=self.load('products');ids=products.product_id.tolist()
        encoder=SentenceTransformer(str(model_path),device=DEVICE);encoder.max_seq_length=self.c['student_max_length']
        chunks=target/'embedding_chunks';chunks.mkdir(exist_ok=True)
        index=None
        for start in range(0,len(products),self.c['chunk_size']):
            path=chunks/f'{start:09d}.npy'
            if not path.exists():
                vectors=encoder.encode(products.text.iloc[start:start+self.c['chunk_size']].tolist(),batch_size=self.c['encode_batch_size'],normalize_embeddings=True)
                tmp=path.with_suffix('.tmp');
                with tmp.open('wb') as f:np.save(f,np.asarray(vectors,dtype='float32'))
                tmp.replace(path)
            vectors=np.load(path)
            if index is None:index=faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
        # 精确Flat索引用于公平算法对照，避免ANN误差混入训练收益。
        faiss.write_index(index,str(target/'index.faiss'))
        bm=SparseBM25(products.text.tolist()) if name=='base' else None
        for split in pending:
            queries=self.load(split)[['query_id','query']].drop_duplicates('query_id')
            outputs={'dense':[],'bm25':[],'hybrid':[]}
            for start in range(0,len(queries),self.c['encode_batch_size']):
                batch=queries.iloc[start:start+self.c['encode_batch_size']]
                qv=encoder.encode(batch['query'].tolist(),normalize_embeddings=True,batch_size=self.c['encode_batch_size']).astype('float32')
                _,neighbors=index.search(qv,min(self.c['top_k'],len(ids)))
                for row,nn in zip(batch.itertuples(),neighbors):
                    ranks={'dense':list(nn)}
                    if bm:
                        ranks['bm25']=list(bm.search(row.query,self.c['top_k']));ranks['hybrid']=rrf(ranks['bm25'],nn,self.c['top_k'])
                    for method,ranking in ranks.items():
                        outputs[method].extend(dict(query_id=row.query_id,product_id=ids[i],score=1/(rank+1)) for rank,i in enumerate(ranking))
            for method,rows in outputs.items():
                if rows:parquet(target/f'{split}_{method}.parquet',pd.DataFrame(rows))
            # complete marker stored only after all methods are written
            parquet(target/f'{split}.parquet',pd.DataFrame(outputs['dense']))
        del encoder,index;release()
    def samples(self):
        if (self.data/'rank_train.parquet').exists():return
        labels=self.load('train');run=pd.read_parquet(self.root/'retrieval/base/train_hybrid.parquet')
        ranks=run.assign(retrieval_rank=run.groupby('query_id').cumcount()).drop(columns='score')
        joined=labels.merge(ranks,on=['query_id','product_id'],how='left');joined['retrieval_rank']=joined.retrieval_rank.fillna(10**9)
        random_rows=[];hard_rows=[];ranking=[];rng=np.random.default_rng(self.c['split_seed'])
        for q,g in joined.groupby('query_id'):
            positives=g[g.esci_label.eq('E')].sort_values(['retrieval_rank','product_id']).head(self.c['max_positives_per_query'])
            negatives=g[g.esci_label.eq('I')].sort_values(['retrieval_rank','product_id'])
            if positives.empty or negatives.empty:continue
            k=min(len(negatives),self.c['negatives_per_positive'])
            for positive in positives.itertuples():
                for name,chosen in [('random',negatives.iloc[rng.choice(len(negatives),k,replace=False)]),('hard',negatives.head(k))]:
                    dest=random_rows if name=='random' else hard_rows
                    dest.extend(dict(query_id=q,query=positive.query,positive=positive.text,negative=r.text,positive_id=positive.product_id,negative_id=r.product_id) for r in chosen.itertuples())
            for label in ['E','I']:
                ranking.append(g[g.esci_label.eq(label)].sort_values(['retrieval_rank','product_id']).head(self.c['rank_samples_per_label']))
        if not ranking:raise ValueError('no E/I training groups')
        parquet(self.data/'triplets_random.parquet',pd.DataFrame(random_rows));parquet(self.data/'triplets_hard.parquet',pd.DataFrame(hard_rows))
        parquet(self.data/'rank_train.parquet',pd.concat(ranking).sort_values(['query_id','product_id']).reset_index(drop=True))
    def candidate_frame(self,split):
        run=pd.read_parquet(self.root/f'retrieval/base/{split}_hybrid.parquet')
        return run.merge(self.load(split)[['query_id','query']].drop_duplicates(),on='query_id',validate='many_to_one').merge(self.load('products'),on='product_id',validate='many_to_one')
    def scored(self,model_path,name,frame,teacher=False):
        directory=self.root/'scores'/name;directory.mkdir(parents=True,exist_ok=True)
        fp=hashlib.sha256(pd.util.hash_pandas_object(frame[['query_id','product_id','query','text']],index=False).values.tobytes()).hexdigest()
        marker=directory/'input.json';meta={'hash':fp,'model':str(model_path),'teacher':teacher}
        if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))!=meta:raise ValueError('score cache mismatch')
        atomic_json(marker,meta)
        files=[directory/f'{i:09d}.parquet' for i in range(0,len(frame),self.c['chunk_size'])]
        pending=[(i,p) for i,p in zip(range(0,len(frame),self.c['chunk_size']),files) if not p.exists()]
        if pending:
            if teacher:
                model=QwenReranker(str(model_path),max_length=self.c['teacher_max_length'])
                # 逐样本检查真实token预算；拒绝静默截断。增大长度需换run配置。
                max_seen=0
                for g in frame.itertuples():
                    body=f'<Instruct>: {TASK}\n<Query>: {g.query}\n<Document>: {g.text}'
                    length=len(model.tokenizer.encode(body,add_special_tokens=False))+len(model.prefix)+len(model.suffix)
                    max_seen=max(max_seen,length)
                if max_seen>self.c['teacher_max_length']:raise ValueError(f'teacher needs {max_seen} tokens, increase teacher_max_length in NEW run')
                atomic_json(directory/'budget.json',{'max_actual':max_seen,'limit':self.c['teacher_max_length'],'truncated':0})
            else:
                tok=AutoTokenizer.from_pretrained(str(model_path));model=AutoModelForSequenceClassification.from_pretrained(str(model_path)).to(DEVICE).eval()
            for start,path in pending:
                part=frame.iloc[start:start+self.c['chunk_size']].copy()
                if teacher:values=model.predict(list(zip(part['query'],part.text)),batch_size=self.c['teacher_batch_size'])
                else:values=self.predict(model,tok,part)
                part['score']=values;parquet(path,part)
                print(name,start+len(part),'/',len(frame),flush=True)
            del model;release()
        return pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    def predict(self,model,tok,frame):
        values=[]
        with torch.inference_mode():
            for start in range(0,len(frame),self.c['batch_size']):
                g=frame.iloc[start:start+self.c['batch_size']]
                x=tok(g['query'].tolist(),g.text.tolist(),padding=True,truncation=True,max_length=self.c['student_max_length'],return_tensors='pt').to(DEVICE)
                values.extend(model(**x).logits.flatten().float().cpu().tolist())
        return np.asarray(values)
    def train(self,kind,random_seed):
        out=self.models/f'{kind}_{random_seed}';out.mkdir(parents=True,exist_ok=True)
        if (out/'complete.json').exists():return out
        dense=kind in ['random','hard'];seed(random_seed)
        initial=self.model('retriever' if dense else 'student')
        frame=self.load(f'triplets_{kind}' if dense else 'rank_train')
        if not dense and kind=='distilled':
            teacher=self.scored(self.model('teacher'),'teacher_train',frame,True)
            assert frame[['query_id','product_id']].reset_index(drop=True).equals(teacher[['query_id','product_id']].reset_index(drop=True))
            frame=frame.assign(teacher=teacher.score.to_numpy())
        if dense:model=SentenceTransformer(initial,device=DEVICE);model.max_seq_length=self.c['student_max_length'];tok=None
        else:tok=AutoTokenizer.from_pretrained(initial);model=AutoModelForSequenceClassification.from_pretrained(initial).to(DEVICE)
        h=hashlib.sha256()
        for value in model.state_dict().values():h.update(value.detach().cpu().numpy().tobytes())
        atomic_json(out/'initialization.json',{'hash':h.hexdigest(),'seed':random_seed,'initial':initial})
        opt=torch.optim.AdamW(model.parameters(),lr=self.c['retriever_lr' if dense else 'student_lr'])
        ck=out/'checkpoint.pt';epoch0=0;batch0=0;history=[]
        if ck.exists():
            # 仅加载本项目自己生成的可信checkpoint；内含优化器与RNG状态。
            state=torch.load(ck,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
            for st in opt.state.values():
                for k,v in st.items():
                    if isinstance(v,torch.Tensor):st[k]=v.to(DEVICE)
            epoch0,batch0=state['epoch'],state['batch'];history=state['history']
            torch.set_rng_state(state['rng'])
            if DEVICE=='cuda' and state['cuda'] is not None:torch.cuda.set_rng_state_all(state['cuda'])
        for epoch in range(epoch0,self.c['epochs']):
            order=np.random.default_rng(random_seed+epoch).permutation(len(frame));model.train()
            for start in range(batch0 if epoch==epoch0 else 0,len(order),self.c['batch_size']):
                g=frame.iloc[order[start:start+self.c['batch_size']]]
                if dense:
                    vectors=[]
                    for column in ['query','positive','negative']:
                        x={k:v.to(DEVICE) for k,v in model.tokenize(g[column].tolist()).items()};vectors.append(model(x)['sentence_embedding'])
                    loss=torch.relu(-torch.nn.functional.cosine_similarity(vectors[0],vectors[1])+torch.nn.functional.cosine_similarity(vectors[0],vectors[2])+.2).mean()
                else:
                    x=tok(g['query'].tolist(),g.text.tolist(),padding=True,truncation=True,max_length=self.c['student_max_length'],return_tensors='pt').to(DEVICE)
                    z=model(**x).logits.flatten();target=torch.tensor(g.esci_label.eq('E').to_numpy(),dtype=torch.float32,device=DEVICE)
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(z,target)
                    if kind=='distilled':
                        temperature=self.c['temperature'];weight=self.c['kd_weight']
                        soft=torch.sigmoid(torch.tensor(g.teacher.to_numpy(),dtype=torch.float32,device=DEVICE)/temperature)
                        loss=(1-weight)*loss+weight*temperature**2*torch.nn.functional.binary_cross_entropy_with_logits(z/temperature,soft)
                if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                history.append({'epoch':epoch,'batch':start,'loss':float(loss.detach())})
                # 每50步/每轮末保存，可从最近检查点继续；不会把半成品当成完成模型。
                if len(history)%50==0 or start+self.c['batch_size']>=len(order):
                    next_start=start+self.c['batch_size'];next_epoch=epoch
                    if next_start>=len(order):next_epoch=epoch+1;next_start=0
                    state=dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=next_epoch,batch=next_start,history=history,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if DEVICE=='cuda' else None)
                    temp=out/'checkpoint.tmp';torch.save(state,temp);temp.replace(ck)
                    print(kind,random_seed,epoch,start,'loss',history[-1]['loss'],flush=True)
            batch0=0
        model.eval()
        if dense:model.save(str(out))
        else:model.save_pretrained(out);tok.save_pretrained(out)
        atomic_json(out/'losses.json',history);atomic_json(out/'complete.json',{'steps':len(history)})
        del model,opt;release();return out
    def report_metric(self,name,split,run):
        metrics=evaluate(self.load(split),run)
        parquet(self.root/f'metrics/{split}/{name}.parquet',metrics)
    def run(self,split='val',training=True):
        self.prepare();self.retrieve(self.model('retriever'),'base',['train',split] if training else [split])
        for method in ['bm25','dense','hybrid']:self.report_metric(method,split,pd.read_parquet(self.root/f'retrieval/base/{split}_{method}.parquet'))
        if training:self.samples()
        candidates=self.candidate_frame(split)
        for role in ['student','teacher']:
            scored=self.scored(self.model(role),f'{role}_{split}',candidates,role=='teacher');self.report_metric(role,split,scored)
        # 教师结果独立输出；蒸馏是对照实验，不预设教师一定优于学生。
        if training:self.scored(self.model('teacher'),'teacher_train',self.load('rank_train'),True)
        for s in self.c['seeds']:
            for kind in ['random','hard','supervised','distilled']:
                path=self.train(kind,s) if training else self.models/f'{kind}_{s}'
                if not (path/'complete.json').exists():raise ValueError('test requires completed training models')
                if kind in ['random','hard']:
                    self.retrieve(path,f'{kind}_{s}',[split]);run=pd.read_parquet(self.root/f'retrieval/{kind}_{s}/{split}.parquet')
                else:run=self.scored(path,f'{kind}_{s}_{split}',candidates)
                self.report_metric(f'{kind}_{s}',split,run)
        self.summary(split)
    def summary(self,split):
        directory=self.root/f'metrics/{split}';tables={p.stem:pd.read_parquet(p).set_index('query_id') for p in directory.glob('*.parquet')}
        result={'scope':json.loads((self.data/'complete.json').read_text(encoding='utf-8'))['scope'],'split':split,'metrics':{},'paired_differences':{}}
        for name,t in tables.items():result['metrics'][name]=t.mean().to_dict()
        pairs=[('bm25','hybrid'),('dense','hybrid'),('hybrid','student'),('student','teacher')]
        pairs += [(f'random_{s}',f'hard_{s}') for s in self.c['seeds']]+[(f'supervised_{s}',f'distilled_{s}') for s in self.c['seeds']]
        for a,b in pairs:
            if a not in tables or b not in tables:continue
            result['paired_differences'][f'{b}-{a}']={}
            for col in ['recall100','ndcg10']:
                d=(tables[b][col]-tables[a][col]).dropna().to_numpy()
                if not len(d):continue
                rng=np.random.default_rng(42);boot=[rng.choice(d,len(d),replace=True).mean() for _ in range(2000)]
                result['paired_differences'][f'{b}-{a}'][col]={'delta':float(d.mean()),'query_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist()}
        for kind in ['random','hard','supervised','distilled']:
            vals=[result['metrics'][f'{kind}_{s}']['ndcg10'] for s in self.c['seeds'] if f'{kind}_{s}' in result['metrics']]
            if vals:result.setdefault('seed_summary',{})[kind]={'ndcg_mean':float(np.mean(vals)),'ndcg_std':float(np.std(vals)),'seeds':len(vals)}
        atomic_json(self.root/f'summary_{split}.json',result)
    def benchmark(self):
        f=self.candidate_frame('val');groups=[g for _,g in f.groupby('query_id')][:self.c['benchmark_queries']]
        output={}
        for s in self.c['seeds']:
            models={};tok=None
            for kind in ['supervised','distilled']:
                path=self.models/f'{kind}_{s}'
                if not (path/'complete.json').exists():raise ValueError('finish training before benchmark')
                tok=AutoTokenizer.from_pretrained(path);models[kind]=AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()
                self.predict(models[kind],tok,groups[0])
            times={k:[] for k in models}
            for repeat in range(self.c['benchmark_repeats']):
                for i,g in enumerate(groups):
                    names=list(models) if (repeat+i)%2==0 else list(reversed(models))
                    for name in names:
                        sync();start=time.perf_counter();self.predict(models[name],tok,g);sync()
                        times[name].append((time.perf_counter()-start)*1000)
            output[str(s)]={n:{'raw_ms':t,'p50_ms':float(np.median(t)),'p95_ms':float(np.percentile(t,95))} for n,t in times.items()}
            del models;release()
        atomic_json(self.root/'benchmark.json',{'scope':'tokenization+reranking; no HTTP; two models resident; synchronized GPU timing',
            'device':DEVICE,'gpu':torch.cuda.get_device_name() if DEVICE=='cuda' else None,'batch':self.c['batch_size'],'candidates':self.c['top_k'],'results':output})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','all','benchmark','summary','test']);p.add_argument('--config',default='config.json');a=p.parse_args()
    e=Experiment(a.config)
    atomic_json(e.root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'device':DEVICE,'gpu':torch.cuda.get_device_name() if DEVICE=='cuda' else None})
    if a.stage=='all':e.run();e.benchmark()
    elif a.stage=='test':e.run('test',training=False)
    elif a.stage=='summary':e.summary('val')
    else:getattr(e,a.stage)()
