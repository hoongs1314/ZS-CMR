import unittest,itertools
import numpy as np
from tools.experiments.depro_puxim.quantize import SharedITQ
from tools.experiments.depro_puxim.evaluate import continuous
class CoreTests(unittest.TestCase):
 def test_itq_orthogonality_descent_and_batch_independence(self):
  r=np.random.default_rng(7);x=r.normal(size=(30,12));y=r.normal(size=(30,12))
  q=SharedITQ().fit(x,y,8,iterations=20)
  np.testing.assert_allclose(q.rotation.T@q.rotation,np.eye(8),atol=1e-10)
  self.assertTrue(np.all(np.diff(q.objectives)<1e-10))
  np.testing.assert_array_equal(q.transform(x[:1]),q.transform(x)[:1])
  np.testing.assert_allclose(q.mean,np.concatenate([x,y]).mean(0))
 def test_continuous_ties_against_exhaustive_rankings(self):
  query=np.array([[1.,0.]],dtype=np.float32);gallery=np.array([[1.,0.],[1.,0.],[0.,1.]],dtype=np.float32)
  ql=np.array([[1,1]],dtype=np.float32);gl=np.array([[1,0],[0,1],[0,1]],dtype=np.float32)
  _,values=continuous(query,gallery,ql,gl,[0],[1],'cpu')
  for name,col in [('seen',0),('unseen',1)]:
   expected=[]
   for first in itertools.permutations([0,1]):
    rel=gl[list(first)+[2],col];expected.append(((np.cumsum(rel)/np.arange(1,4))*rel).sum()/rel.sum())
   self.assertAlmostEqual(values[name][0,0],np.mean(expected),places=12)
if __name__=='__main__':unittest.main()
