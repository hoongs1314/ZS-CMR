import copy
import unittest
from .full_eval import check_batch,DATASETS


class FullEvaluationTests(unittest.TestCase):
    def batch(self,bits):
        return dict(complete=True,expected=9,runs=[dict(dataset=d,fold=f,complete=True,
            method='PuXIM-ML',encoder='itq_rotation_pq',bits=bits,itq_dimension=bits,subspaces=bits//8,
            centroids=256,fit_pairs=5000,fit_vectors=10000,seed=2024,fit_iterations=50,
            retrain_network=False,refit_itq=False) for d in DATASETS for f in [1,2,3]])

    def test_exact_matrix_and_distinct_folds(self):
        for bits in [8,16,32,64,128]:check_batch(self.batch(bits),bits)
        b=self.batch(32);b['runs'][-1]=copy.deepcopy(b['runs'][0])
        with self.assertRaises(AssertionError):check_batch(b,32)

    def test_reject_different_fit_or_dimension(self):
        for field,value in [('fit_pairs',4000),('itq_dimension',64),('subspaces',8),('seed',1)]:
            b=self.batch(32);b['runs'][0][field]=value
            with self.assertRaises(AssertionError):check_batch(b,32)


if __name__=='__main__':unittest.main()
