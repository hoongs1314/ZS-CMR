import tempfile
import unittest
from pathlib import Path
import numpy as np
from .pq import ProductQuantizer
from .itq_adapter import ITQProjection


class PQTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.RandomState(2024).normal(size=(160,8))
        self.pq=ProductQuantizer(2,8,15).fit(self.x)

    def test_adc_matches_explicit_reconstruction(self):
        codes=self.pq.encode(self.x)
        queries=self.x[:7]+0.17
        brute=((queries[:,None]-self.pq.decode(codes)[None])**2).sum(-1)
        np.testing.assert_allclose(self.pq.adc(queries,codes),brute,rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(self.pq.encode(self.x,7),codes)

    def test_save_reload_and_query_independence(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'pq.npz';self.pq.save(path);q=ProductQuantizer.load(path)
            np.testing.assert_array_equal(q.encode(self.x),self.pq.encode(self.x))
            old=q.codebooks.copy();q.adc(self.x[:3]*100,q.encode(self.x))
            np.testing.assert_array_equal(old,q.codebooks)
            with self.assertRaises(FileExistsError):q.save(path)

    def test_itq_adapter_exact(self):
        rng=np.random.RandomState(5);mean=rng.normal(size=8);pc=np.linalg.qr(rng.normal(size=(8,4)))[0];r=np.linalg.qr(rng.normal(size=(4,4)))[0]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'itq.npz';np.savez(path,mean=mean,pc=pc,rotation=r)
            np.testing.assert_array_equal(ITQProjection(path).transform(self.x),(self.x-mean)@pc@r)

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):ProductQuantizer(3,8).fit(self.x)


if __name__=='__main__':unittest.main()
