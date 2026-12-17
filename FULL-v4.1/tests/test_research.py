import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score import *
from calibration import *
import pandas as pd
from sklearn.metrics import roc_auc_score
class Research(unittest.TestCase):
    def test_conformal(self):
        rng=np.random.default_rng(32)
        for n in [5,9,10,19,20,39,99,199]:
            cal=rng.integers(0,10,n)
            s=np.arange(-1,12)
            expected=(1+(cal[:,None]>=s).sum(0))/(n+1)
            np.testing.assert_array_equal(pvalue(cal,s),expected)
            for a in [*MODES.values(),.15]:
                np.testing.assert_array_equal(expected<=a,s>cutoff(cal,a))
        self.assertEqual(cutoff(np.arange(39),.05),37)
        self.assertTrue(np.isinf(cutoff(np.arange(38),.025)))
        with self.assertRaises(ValueError):pvalue([],2)
    def test_manifest(self):
        cfg=frozen()
        self.assertEqual(cfg['dev'],DEV)
        official=pd.read_csv(OLD/'data/manifests/1cls.csv')
        seen={}
        for cat,g in official.groupby('object'):
            split=json.loads((CACHE/f'{cat}.json').read_text())
            test=g.query("split=='test'")
            train=set(g.query("split=='train' and label=='normal'").image)
            paths=pd.read_csv(P/f'{cat}.csv').query('seed == 42').path.tolist()
            self.assertEqual(paths,test.image.tolist())
            self.assertEqual(len(split['cal']),39)
            for refs in split['refs'].values():
                self.assertTrue(set(split['cal']+refs)<=train)
                self.assertFalse(set(split['cal'])&set(refs))
            for file,h in split['hashes'].items():
                self.assertNotIn(h,seen,(file,seen.get(h)))
                seen[h]=file
        self.assertEqual(len(official.object.unique()),12)
    def test_predictions(self):
        allruns=pd.read_csv(M/'image.csv')
        self.assertEqual(len(allruns),180)
        self.assertEqual(allruns.query("role=='independent'").category.nunique(),9)
        for cat,g in allruns.groupby('category'):
            d=pd.read_csv(P/f'{cat}.csv')
            for row in g.itertuples():
                a=d[d.seed==row.seed]
                pred=a[row.mode]
                counts=binary_metrics(a.y,pred)
                self.assertEqual([row.tp,row.tn,row.fp,row.fn],[counts[k] for k in ['tp','tn','fp','fn']])
                self.assertAlmostEqual(a[row.mode+'_accepted'].mean(),row.coverage)
                if row.mode in MODES:
                    np.testing.assert_array_equal(pred,a.p<=MODES[row.mode])
                    self.assertAlmostEqual(roc_auc_score(a.y,a.score),row.auc,places=5)
    def test_masks(self):
        for cat,rows in pd.read_csv(M/'masks.csv').groupby('category'):
            d=pd.read_csv(P/f'{cat}.csv')
            for row in rows.itertuples():
                g=d[d.seed==row.seed]
                tp,po,gt=[g[row.method+'_'+k].sum() for k in ['tp','pos','gt']]
                self.assertAlmostEqual(row.iou,tp/(po+gt-tp))
    def test_budget(self):
        b=pd.read_csv(M/'budgets.csv')
        self.assertTrue((b.refs+b.n==b.total).all())
        for mode,a in MODES.items():
            g=b[b['mode']==mode]
            np.testing.assert_array_equal(g.cut.isna(),1/(g.n+1)>a)
if __name__=='__main__':unittest.main(verbosity=2)
