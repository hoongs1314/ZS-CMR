import unittest,itertools
import numpy as np
from evaluation.metrics.continuous import evaluate_cosine
class CoreTests(unittest.TestCase):
 def test_continuous_ties_against_exhaustive_rankings(self):
  query=np.array([[1.,0.]],dtype=np.float32);gallery=np.array([[1.,0.],[1.,0.],[0.,1.]],dtype=np.float32)
  ql=np.array([[1,1]],dtype=np.float32);gl=np.array([[1,0],[0,1],[0,1]],dtype=np.float32)
  _,values=evaluate_cosine(query,gallery,ql,gl,[0],[1],'cpu')
  for name,col in [('seen',0),('unseen',1)]:
   expected=[]
   for first in itertools.permutations([0,1]):
    rel=gl[list(first)+[2],col];expected.append(((np.cumsum(rel)/np.arange(1,4))*rel).sum()/rel.sum())
   self.assertAlmostEqual(values[name][0,0],np.mean(expected),places=12)
if __name__=='__main__':unittest.main()
