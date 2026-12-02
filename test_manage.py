import copy, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from manage import report, shrink, numeric_leaves

class ManagementTests(unittest.TestCase):
    def test_all_numbers_and_negative_results(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            summary={'scope':'test fixture','split':'val','metrics':{'bm25':{'recall100':.6},'dense':{'recall100':.7},'hybrid':{'recall100':.5}},
                'paired_differences':{'hybrid-bm25':{'recall100':{'delta':-.1,'query_bootstrap_ci95':[-.2,0]}}},
                'seed_summary':{k:{'ndcg_mean':v,'ndcg_std':.01,'seeds':3} for k,v in [('random',.7),('hard',.6),('supervised',.8),('distilled',.75)]}}
            benchmark={'scope':'reranking only','results':{'42':{'supervised':{'p95_ms':12.3456789,'raw_ms':[1,2]},'distilled':{'p95_ms':14.0}}}}
            for name,obj in [('summary_val.json',summary),('benchmark.json',benchmark)]:
                (p/name).write_text(json.dumps(obj),encoding='utf-8')
            output=report(p).read_text(encoding='utf-8')
            for obj in [summary,benchmark]:
                for path,value in numeric_leaves(obj):self.assertIn(f'`{path}` | {value}',output)
            self.assertIn('12.3456789/14.0 ms',output)
            self.assertIn('配对差值为 -0.1',output)
            (p/'benchmark.json').unlink()
            self.assertIn('延迟结果未产出',report(p).read_text(encoding='utf-8'))
    def test_shrink_only_writes_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);c=json.loads(Path('config.json').read_text());c.update(run_dir=str(p/'run'),raw_dir=str(p/'missing'))
            source=p/'config.json';source.write_text(json.dumps(c));before=source.read_bytes()
            with patch('manage.required_products',return_value=25001):out=shrink(source)
            self.assertEqual(source.read_bytes(),before)
            self.assertEqual(set(x.name for x in p.iterdir()),{'config.json','config.resume.json'})
            new=json.loads(out.read_text());self.assertEqual(new['corpus_size'],25001)
            self.assertEqual(new['seeds'],[42]);self.assertEqual(new['eval_queries'],200)
            self.assertEqual(new['train_queries'],300)
    def test_no_data_keeps_corpus(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);c=json.loads(Path('config.json').read_text());c.update(run_dir=str(p/'run'),raw_dir=str(p/'missing'))
            source=p/'config.json';source.write_text(json.dumps(c))
            with patch('manage.required_products',return_value=None):out=shrink(source)
            self.assertEqual(json.loads(out.read_text())['corpus_size'],50000)

if __name__=='__main__':unittest.main()
