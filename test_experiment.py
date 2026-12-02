"""离线单元测试：评估语义、倒排检索、配置隔离与真实训练检查点恢复。"""
import json, tempfile, unittest, gc
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
from experiment import SparseBM25, rrf, evaluate, Experiment, parquet, seed

class Tests(unittest.TestCase):
    def test_retrieval(self):
        b=SparseBM25(['iphone 15 case','red dress','iphone 14 case'])
        self.assertEqual(int(b.search('15',1)[0]),0)
        self.assertEqual(rrf([0,1],[1,2],2)[0],1)
    def test_metrics(self):
        labels=pd.DataFrame([['q','a','E'],['q','b','I']],columns=['query_id','product_id','esci_label'])
        run=pd.DataFrame([['q','a',2],['q','b',1]],columns=['query_id','product_id','score'])
        result=evaluate(labels,run)
        self.assertEqual(result.ndcg10.iloc[0],1)
        self.assertEqual(result.recall100.iloc[0],1)
        with self.assertRaises(ValueError):evaluate(labels,pd.concat([run,run]))
        with self.assertRaises(ValueError):evaluate(labels,run.iloc[:0])
    def test_resume(self):
        # 小型真实BERT，训练两轮。第一次在保存第一轮checkpoint后人为中断，
        # 恢复后必须与不中断训练的所有参数完全一致（CPU测试）。
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);initial=root/'initial';initial.mkdir()
            (initial/'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nphone\ncase\nshoe\n',encoding='utf-8')
            tok=BertTokenizerFast(vocab_file=str(initial/'vocab.txt'));tok.save_pretrained(initial)
            seed(1);model=BertForSequenceClassification(BertConfig(vocab_size=8,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,num_labels=1))
            model.save_pretrained(initial)
            base=json.loads(Path('config.json').read_text())
            base.update(epochs=2,batch_size=2,student_max_length=16,student_lr=1e-4)
            data=pd.DataFrame({'query_id':['q']*4,'product_id':['a','b','c','d'],'query':['phone']*4,'text':['phone case','shoe','case','shoe'],'esci_label':['E','I','E','I']})
            instances=[]
            for name in ['continuous','resumed']:
                c={**base,'run_dir':str(root/name)};path=root/f'{name}.json';path.write_text(json.dumps(c))
                e=Experiment(path);parquet(e.data/'rank_train.parquet',data);instances.append(e)
            with patch('experiment.DEVICE','cpu'),patch.object(Experiment,'model',return_value=str(initial)):
                full=instances[0].train('supervised',42)
                original_save=torch.save
                def interrupt(obj,path,*args,**kwargs):
                    original_save(obj,path,*args,**kwargs)
                    # 首轮checkpoint已原子提交，第二轮末保存时打断。
                    if obj.get('epoch')==2:raise RuntimeError('simulated interruption')
                with patch('experiment.torch.save',side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError,'simulated'):instances[1].train('supervised',42)
                restored=instances[1].train('supervised',42)
            a={k:v.clone() for k,v in BertForSequenceClassification.from_pretrained(full).state_dict().items()}
            b={k:v.clone() for k,v in BertForSequenceClassification.from_pretrained(restored).state_dict().items()}
            gc.collect()
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            config=root/'continuous.json';obj=json.loads(config.read_text());obj['epochs']=3;config.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):Experiment(config)

if __name__=='__main__':unittest.main()
