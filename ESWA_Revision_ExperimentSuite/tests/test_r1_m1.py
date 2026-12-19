import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
from modules.r1_m1.core import contexts,evaluate_logits,paired,holm,manifest_sha,read_json,FROZEN
from modules.r1_m1 import report
from modules.r1_m1.paths import make_plan

class PureTests(unittest.TestCase):
    def test_contexts_no_gap_no_overlap(self):
        rid=np.array([1]*21+[2]*11);ci=np.r_[np.arange(10),np.arange(12,23),np.arange(11)]
        out=contexts(rid,ci)
        self.assertEqual(out.shape,(3,10))
        self.assertTrue((np.diff(ci[out],axis=1)==1).all())
        self.assertEqual(len(set(out.flatten())),30)

    def test_identical_context_and_no_future_evidence(self):
        y=np.repeat([0,1],10);r=np.repeat([1,2],10);c=np.tile(np.arange(10),2);gi=np.arange(20)
        z=np.eye(2)[y]*4.;z[0]=[0,1]
        a,ap=evaluate_logits(z,y,r,c,gi,2)
        self.assertEqual(a['first']['accuracy'],.5)
        self.assertEqual(a['last']['accuracy'],1.)
        z2=z.copy();z2[9]=[-100,100]
        b,_=evaluate_logits(z2,y,r,c,gi,2)
        self.assertEqual(a['first'],b['first'])
        self.assertEqual(a['context_id_sha256'],b['context_id_sha256'])
        self.assertEqual(ap['predictions'].shape,(2,10))

    def test_paired(self):
        r=paired([0,0,0]);self.assertEqual(r['wilcoxon_p'],1)
        self.assertEqual(r['paired_t_p'],1)
        r=paired([1,2,3]);self.assertAlmostEqual(r['mean'],2)
        self.assertEqual(r['wins'],3)
        rows=holm([{'paired_t_p':.01},{'paired_t_p':.02},{'paired_t_p':.03}])
        self.assertEqual([x['paired_t_p_holm'] for x in rows],[.03,.04,.04])

    def test_archive_actual_results(self):
        refs=read_json(FROZEN)
        self.assertEqual(len(refs['datasets']),3)
        self.assertEqual(len(refs['components']),10)
        with tempfile.TemporaryDirectory() as td:
            rows=report.historical(refs,['shipsear','deepship','wolfset'],list(range(42,52)),Path(td))
            r=next(x for x in rows if x['dataset']=='shipsear' and x['metric']=='accuracy')
            self.assertAlmostEqual(r['ce_gain_mean_pp'],8.)
            self.assertAlmostEqual(r['wjct_gain_mean_pp'],6.7142857142857)
            self.assertAlmostEqual(r['mean'],-1.2857142857143)
            self.assertEqual(r['n'],10)
            self.assertTrue((Path(td)/'historical_seed_pairs.csv').exists())

    def test_cohort_plan(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);c={'base':td,'extra_project':'extra','final_project':'final','source_projects':{'shipsear':'ship'}}
            for s in [42,43]:
                f=p/'extra'/f'outputs/robustness_models/ce/shipsear/seed{s}/model.pth';f.parent.mkdir(parents=True);f.touch()
            # A single old CE checkpoint cannot cause per-seed cohort mixing.
            f=p/'extra'/'outputs/ce_multiseed/shipsear/seed42/model.pth';f.parent.mkdir(parents=True);f.touch()
            rows=make_plan(c,['shipsear'],[42,43],'auto',False)
            self.assertTrue(all(r['ce_cohort']=='robustness_checkpoint_cohort' for r in rows))
            self.assertTrue(all('robustness_models' in r['ce_checkpoint'] for r in rows))

    def test_factorial_difference_in_differences(self):
        # Synthetic numbers are unit-test data only, never output as actual evidence.
        def ev(x):
            m={'accuracy':x,'macro_f1':x};return {'all3':m,'first':m,'last':m,'n_contexts':2}
        records={s:{v:ev(x) for v,x in {'context_full':.5,'full_worst':.6,'full_bag':.55,'worst_jk_bag':.7}.items()} for s in (42,43)}
        with tempfile.TemporaryDirectory() as td:
            rows=report.factorial(records,td,td)
            r=next(r for r in rows if r['metric']=='accuracy' and r['endpoint']=='last' and r['effect']=='interaction_pp')
            self.assertAlmostEqual(r['mean'],5)
            self.assertTrue((Path(td)/'factorial_interaction_by_seed.csv').exists())

@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch not installed in local packaging environment; run on AutoDL')
class TorchTests(unittest.TestCase):
    def test_loss_full_worst_backprop(self):
        import torch
        import torch.nn.functional as F
        from modules.r1_m1.runtime import new_model,objective
        torch.set_num_threads(2)
        m=new_model('shipsear').eval()
        feat=m.forward_features(torch.randn(4,1,128,47));labels=torch.tensor([0,1])
        z=m.logits_from_features(feat);y=labels[:,None].expand(2,2).reshape(-1)
        full=F.cross_entropy(z,y)
        jack=torch.stack([F.cross_entropy(m.logits_from_features(m.leave_quarter_out(feat,q,4)),y,reduction='none') for q in range(4)],1).max(1).values.mean()
        expected=(full+jack)/2
        actual=objective(m,feat,labels,2,2,'full_worst')
        self.assertTrue(torch.allclose(expected,actual))
        actual.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertEqual(sum(p.numel() for p in m.parameters()),177377)

    def test_sampler_legacy_matches_contract(self):
        from modules.r1_m1.runtime import HistoricalSampler
        class DS:
            rid=np.array([1]*3+[2]*12);ci=np.r_[0,2,3,np.arange(12)];y=np.r_[np.zeros(3),np.ones(12)]
        a=HistoricalSampler(DS(),10,12,48);b=HistoricalSampler(DS(),10,12,48)
        self.assertTrue(np.array_equal(a.sample(),b.sample()))
        self.assertEqual(a.audit()['sampled_groups'],12)

if __name__=='__main__':unittest.main()
