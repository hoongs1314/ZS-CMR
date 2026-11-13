import itertools
import unittest
import tempfile
import numpy as np
from integration.protocol import tie_metrics, evaluate

class TieTests(unittest.TestCase):
    def test_exhaustive(self):
        for labels in itertools.product([0,1], repeat=5):
            d=np.array([0,0,1,1,1]); y=np.array(labels)
            values=[]
            for a in itertools.permutations([0,1]):
                for b in itertools.permutations([2,3,4]):
                    hit=y[list(a+b)]; precision=np.cumsum(hit)/np.arange(1,6)
                    values.append([sum(hit*precision)/max(1,sum(hit)),sum(hit[:3])/3,
                                   sum((hit*precision)[:3])/max(1,min(3,sum(hit)))])
            np.testing.assert_allclose(tie_metrics(d,y,3),np.mean(values,0),atol=1e-14)
    def test_permutation_and_small_gallery(self):
        d=np.array([2,0,1,0]); y=np.array([1,0,1,1]); order=[3,2,0,1]
        np.testing.assert_allclose(tie_metrics(d,y),tie_metrics(d[order],y[order]))
        self.assertEqual(tie_metrics(d,y)[1],.75)
        np.testing.assert_array_equal(tie_metrics(d,np.zeros(4)),np.zeros(3))
    def test_no_ties(self):
        np.testing.assert_allclose(tie_metrics([0,1,2],[1,0,1]),[(1+2/3)/2,2/3,(1+2/3)/2])
    def test_semantics_and_empty_group(self):
        q=np.ones((1,128),np.int8)
        g=np.array([np.ones(128),-np.ones(128)],dtype=np.int8)
        with tempfile.TemporaryDirectory() as out:
            result=evaluate(q,q,g,g,np.array([[1,1]],bool),np.array([[1,0],[0,1]],bool),[0],[1],out)['i2t']
        self.assertEqual(result['seen_semantics']['mAP@ALL'],1)
        self.assertEqual(result['unseen_semantics']['mAP@ALL'],.5)
        self.assertIsNone(result['pure_unseen']['mAP@ALL'])

if __name__=='__main__': unittest.main()
