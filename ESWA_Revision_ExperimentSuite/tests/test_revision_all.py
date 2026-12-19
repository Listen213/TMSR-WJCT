import unittest,importlib.util
import numpy as np
from modules.revision_all.protocol import (strict_manifest,assert_partition,FIXED,sliding_windows,prefix,fit_temperature,calibration,stop_indices,choose_rule,mmsi_from_row)
class Pure(unittest.TestCase):
    def test_split(self):
        test=np.array(sorted(FIXED));dev=np.array([100+i for i in range(70)])
        rid=np.concatenate([np.repeat(dev,10),np.resize(test,767)])
        # fixture unique recordings, class labels consistent
        y=np.concatenate([np.repeat(np.arange(70)%5,10),np.resize(np.arange(20)%5,767)])
        m=strict_manifest(rid,y,42,np.arange(700,1467))
        q=assert_partition(m,rid,y);self.assertEqual(q["train_recordings"],56);self.assertEqual(q["val_recordings"],14);self.assertEqual(q["test_recordings"],20)
        self.assertEqual(len(m["test_indices"]),767)
    def test_windows(self):
        r=np.array([1]*21+[2]*9);ci=np.array(list(range(10))+list(range(11,22))+list(range(9)))
        a=sliding_windows(r,ci);self.assertEqual(len(a),3);self.assertTrue(np.all(np.diff(ci[a],axis=1)==1))
    def test_future(self):
        z=np.random.default_rng(3).normal(size=(4,10,5));a=prefix(z);z[:,4:]+=100
        np.testing.assert_array_equal(a[:,:4],prefix(z)[:,:4])
    def test_calibration(self):
        z=np.random.default_rng(3).normal(size=(50,10,5));y=np.arange(50)%5;t=fit_temperature(z,y)
        self.assertTrue(.05<=t<=20);self.assertTrue(np.array_equal(z.argmax(2),(z/t).argmax(2)))
        self.assertTrue(np.isfinite(calibration(z[:,0],y)["nll"]))
        self.assertIsNotNone(choose_rule(z,y,5,"confidence",[.5,.8,1.1]))
    def test_stop(self):
        z=np.zeros((2,10,2));z[:,:,0]=3
        np.testing.assert_array_equal(stop_indices(z,"stability",3),[2,2])
        np.testing.assert_array_equal(stop_indices(z,"confidence",1.1),[9,9])
    def test_mmsi(self):
        self.assertEqual(mmsi_from_row({"vessel_name_raw":"SHIP 123456789"}),("123456789",False))
        self.assertEqual(mmsi_from_row({"vessel_name_raw":"SHIP 20260101"}),(None,False))
        self.assertEqual(mmsi_from_row({"vessel_name_raw":"SHIP 123456789","MMSI":"999999999"}),(None,True))
@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch absent; AutoDL must run these tests")
class Torch(unittest.TestCase):
    def test_models(self):
        import torch
        from modules.revision_all.models import build,nparams,PrefixGRU
        from modules.revision_all.train import training_loss,state_sha
        from modules.r1_m1.runtime import seed_all
        torch.set_num_threads(2);nc=5
        seed_all(42);a=build("tmsr",nc);seed_all(42);b=build("tmsr",nc);self.assertEqual(state_sha(a),state_sha(b))
        x=torch.randn(20,1,128,47);y=torch.tensor([[0]*10,[1]*10])
        for name in ("tmsr","mean","stats"):
            m=build(name,nc);self.assertLess(abs(nparams(m)-nparams(a))/nparams(a),.02)
            loss=training_loss(m,x,y,name,"worst_jk_bag",1);loss.backward();self.assertTrue(torch.isfinite(loss))
            m.eval()
            with torch.no_grad():
                z=m(x[:2]);self.assertEqual(z.shape,(2,5))
                f=m.forward_features(x[:2]);self.assertTrue(torch.allclose(m.logits_from_features(f),m.logits_from_features(f.flip(-1)),atol=1e-5,rtol=1e-5))
        for name in ("uatfsn","crnn","lhk","resnet18","efficientnet_b0"):
            m=build(name,nc).eval()
            with torch.no_grad():self.assertEqual(tuple(m(x[:2]).shape),(2,nc))
        g=PrefixGRU(5).eval();h=torch.randn(3,10,80)
        with torch.no_grad():self.assertTrue(torch.allclose(g(h)[:,:4],g(h[:,:4]),atol=1e-5,rtol=1e-5))
if __name__=="__main__":unittest.main()
