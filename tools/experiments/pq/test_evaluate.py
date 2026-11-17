import unittest
import numpy as np
from tools.quantization import ProductQuantizer
from evaluation.metrics.continuous import score_row
from .evaluate import evaluate_adc


class EvaluationTests(unittest.TestCase):
    def test_exact_ties_permutation_and_label_scopes(self):
        pq=ProductQuantizer(2,2)
        pq.codebooks=np.array([[[0.],[1.]],[[0.],[1.]]])
        q=np.array([[0.,0.],[1.,1.],[0.5,0.5]])
        codes=np.array([[0,0],[0,0],[1,1],[0,1],[1,0]],dtype=np.uint8)
        ql=np.array([[1,0],[0,1],[1,1]])
        gl=np.array([[0,1],[1,0],[0,1],[1,0],[1,1]])
        m,a=evaluate_adc(pq,q,codes,ql,gl,[0],[1],device='cpu',batch_size=2)
        for scope,cols in [('any',[0,1]),('seen',[0]),('unseen',[1])]:
            expected=np.array([score_row(-pq.adc(q,codes)[i],(ql[i,cols]@gl[:,cols].T)>0) for i in range(len(q))])
            np.testing.assert_allclose(a[scope],expected,atol=1e-12)
        order=np.array([3,1,4,0,2])
        _,other=evaluate_adc(pq,q,codes[order],ql,gl[order],[0],[1],device='cpu')
        for scope in a:np.testing.assert_allclose(a[scope],other[scope],atol=1e-12)
        self.assertEqual(m['mixed_unseen_semantics']['queries'],1)


if __name__=='__main__':unittest.main()
