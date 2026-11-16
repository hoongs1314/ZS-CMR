import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
from evaluation.evaluate_features import load_features,normalize,positions
from evaluation.metrics.continuous import evaluate_cosine,score_row

class ContinuousStage1Tests(unittest.TestCase):
    def test_device_formula_matches_reference(self):
        import torch
        from evaluation.metrics.continuous import score_batch_torch
        rng=np.random.default_rng(23)
        for n in [1,3,50,51,127,1024]:
            for all_tied in [False,True]:
                scores=np.ones((5,n),dtype=np.float32) if all_tied else rng.integers(-3,4,(5,n)).astype(np.float32)
                relevant=rng.integers(0,2,(5,n)).astype(bool);relevant[0]=False;relevant[1]=True
                actual=score_batch_torch(torch.from_numpy(scores),{'any':torch.from_numpy(relevant)})['any']
                expected=np.array([score_row(a,b) for a,b in zip(scores,relevant)])
                np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)

    def test_raw_npz_ignores_codes_and_aligns_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'codes.npz'
            np.savez(p,query_rows=[2,1],gallery_rows=[4,3],query_image_embeddings=np.array([[3.,4.],[0.,2.]]),
                     query_text_embeddings=np.array([[3.,4.],[0.,2.]]),gallery_image_embeddings=np.array([[0.,2.],[3.,4.]]),
                     gallery_text_embeddings=np.array([[0.,2.],[3.,4.]]),query_image_codes=np.ones((2,8),dtype=np.int8))
            out,_=load_features(p,{'query':np.array([1,2]),'gallery':np.array([3,4])})
            np.testing.assert_allclose(out['query_image'],[[0.,1.],[.6,.8]])
            self.assertEqual(out['query_image'].shape[1],2)
    def test_invalid_features_and_missing_ids_fail(self):
        for bad in [np.array([[1,-1]],dtype=np.int8),np.zeros((1,2)),np.array([[np.nan,1.]])]:
            with self.assertRaises(ValueError):normalize(bad)
        with self.assertRaises(ValueError):positions([1,2],[3])
        with self.assertRaises(ValueError):positions([1,1],[1])
    def test_all_scopes_match_direct_scoring(self):
        q=normalize(np.array([[1.,0.],[0.,1.],[1.,1.]]))
        g=normalize(np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]]))
        ql=np.array([[1,0],[0,1],[1,1]]);gl=np.array([[1,0],[0,1],[0,1],[1,1]])
        metrics,arrays=evaluate_cosine(q,g,ql,gl,[0],[1],device='cpu',batch_size=1)
        for scope,cols in [('any',[0,1]),('seen',[0]),('unseen',[1])]:
            for i in range(len(q)):
                expected=score_row(q[i]@g.T,(ql[i,cols]@gl[:,cols].T)>0)
                np.testing.assert_allclose(arrays[scope][i],expected,rtol=0,atol=1e-12)
        self.assertEqual(metrics['seen_semantics']['queries'],2)
        self.assertEqual(metrics['unseen_semantics']['queries'],2)
        self.assertEqual(metrics['pure_unseen']['queries'],1)
        self.assertEqual(metrics['mixed_unseen_semantics']['queries'],1)
    def test_ties_against_exhaustive_permutations(self):
        values=[]
        for order in itertools.permutations([1,0,1]):
            a=np.array(order);values.append(((np.cumsum(a)/np.arange(1,4))*a).sum()/2)
        self.assertAlmostEqual(score_row(np.ones(3),[1,0,1])[0],np.mean(values),places=12)
    def test_empty_and_zero_relevance(self):
        _,arrays=evaluate_cosine(np.array([[1.,0.]],dtype=np.float32),np.array([[1.,0.]],dtype=np.float32),
                                np.array([[1,0]]),np.array([[0,1]]),[0],[1],device='cpu')
        self.assertEqual(arrays['seen'][0,0],0.)
if __name__=='__main__':unittest.main()
