"""合成数据验证编码公式、梯度、接口和固定训练索引；不运行真实正式实验。"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from evaluation.evaluate_features import load_features,normalize
from .features import training_pairs,pack,unpack
from .spectral import SpectralHash
from .bihalf import BiHalfHash,BiHalfFunction
from .run import select_jobs,continuous_reference
from evaluation.evaluate_features import sha,write_json


class PosthocTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        rng=np.random.default_rng(42)
        self.image=normalize(rng.normal(size=(24,8)))
        self.text=normalize(self.image+.1*rng.normal(size=self.image.shape))

    def test_bihalf_reference_gradient(self):
        u=torch.tensor([[.2,-.6],[.8,.4],[-.3,.1],[.1,-.2]],requires_grad=True)
        b=BiHalfFunction.apply(u,6.)
        expected=torch.tensor([[1.,-1.],[1.,1.],[-1.,1.],[-1.,-1.]])
        torch.testing.assert_close(b,expected)
        grad=torch.arange(8,dtype=torch.float32).reshape(4,2)/7
        b.backward(grad)
        torch.testing.assert_close(u.grad,grad+6*(u.detach()-expected)/8)
        self.assertTrue(torch.equal(b.sum(0),torch.zeros(2)))

    def test_spectral_matlab_equations(self):
        model=SpectralHash(16).fit(self.image,self.text)
        x=np.r_[self.image,self.text].astype(float)
        projected=(x-model.mean)@model.pc
        lo=projected.min(0)-np.finfo(float).eps
        hi=projected.max(0)+np.finfo(float).eps
        ranges=hi-lo
        counts=np.ceil(17*ranges/ranges.max()).astype(int)
        modes=np.zeros((1+sum(counts-1),len(ranges)))
        m=1
        for axis,count in enumerate(counts):
            modes[m:m+count-1,axis]=np.arange(1,count);m+=count-1
        eigenvalues=np.sum((modes*(np.pi/ranges))**2,axis=1)
        modes=modes[np.argsort(eigenvalues,kind='stable')[1:17]]
        actual_modes=np.zeros_like(modes)
        actual_modes[np.arange(16),model.axes]=model.frequencies
        np.testing.assert_array_equal(actual_modes,modes)
        original_x=x@model.pc  # MATLAB不减均值；区间一起平移后应等价。
        original_lo=original_x.min(0)-np.finfo(float).eps
        original_hi=original_x.max(0)+np.finfo(float).eps
        u=np.stack([np.sin((original_x-original_lo)*(mode*np.pi/(original_hi-original_lo))+np.pi/2).prod(1) for mode in modes],axis=1)
        np.testing.assert_array_equal(model.encode(x),np.where(u>=0,1,-1))

    def test_save_reload_shared_and_batch_invariance(self):
        for model in [SpectralHash(32).fit(self.image,self.text),BiHalfHash(32,epochs=2).fit(self.image,self.text)]:
            before=model.encode(self.image)
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'encoder.npz';model.save(path)
                loaded=type(model).load(path)
                np.testing.assert_array_equal(before,loaded.encode(self.image))
                np.testing.assert_array_equal(before[::-1],loaded.encode(self.image[::-1]))
                np.testing.assert_array_equal(before,np.concatenate([loaded.encode(x[None]) for x in self.image]))
                with self.assertRaises(FileExistsError):model.save(path)
            np.testing.assert_array_equal(before,unpack(pack(before),model.bits))
            # 相同模态输入获得同一码；编码器没有模态分支。
            np.testing.assert_array_equal(before,model.encode(self.image.copy()))

    def test_deterministic_fitting_and_update(self):
        a=BiHalfHash(16,epochs=2).fit(self.image,self.text)
        b=BiHalfHash(16,epochs=2).fit(self.image,self.text)
        np.testing.assert_array_equal(a.weight,b.weight)
        self.assertGreater(a.parameter_change_l2,0)
        self.assertTrue(all(np.isfinite(x['loss']) for x in a.history))

    def test_64d_to_128bit_and_other_model_dimensions(self):
        rng=np.random.default_rng(17)
        for dim in [64,512,1024]:
            x=normalize(rng.normal(size=(12,dim)))
            for model in [SpectralHash(128).fit(x,x),BiHalfHash(128,epochs=1).fit(x,x)]:
                self.assertEqual(model.encode(x).shape,(12,128))
                self.assertTrue(np.isin(model.encode(x),[-1,1]).all())

    def test_fixed_train_only_and_npz_npy_adapters(self):
        rows=np.array([9,3,8,1,7,5]);split=dict(train=np.array([7,8,1]),query=np.array([9,3]),gallery=np.array([1,8,5,7]),eligible=rows)
        x=self.image[:6];t=self.text[:6]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);np.save(root/'rows.npy',rows);np.save(root/'image.npy',x);np.save(root/'text.npy',t)
            a,_=load_features(root,split)
            np.savez(root/'source.npz',query_rows=rows[:2],gallery_rows=rows[2:],
                     query_image_embeddings=x[:2],query_text_embeddings=t[:2],gallery_image_embeddings=x[2:],gallery_text_embeddings=t[2:],
                     gallery_image_codes=np.full((4,128),999))
            b,_=load_features(root/'source.npz',split)
            for key in a:np.testing.assert_array_equal(a[key],b[key])
            i,t,used=training_pairs(a,split)
            np.testing.assert_array_equal(used,[7,8,1]);np.testing.assert_allclose(i,a['gallery_image'][[3,1,0]])
            a['query_image'][:]=999
            np.testing.assert_array_equal(i,training_pairs(a,split)[0])
            self.assertTrue(set(training_pairs(a,split,2)[2]).issubset(set(split['train'])))

    def test_degenerate_rejected(self):
        with self.assertRaises(ValueError):SpectralHash(16).fit(np.ones((5,8)),np.ones((5,8)))
        with self.assertRaises(ValueError):BiHalfHash(16,batch_size=7)
        with self.assertRaises(ValueError):pack(np.array([[0,1]]))

    def test_stage1_changed_input_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);feature=root/'feature.npy';np.save(feature,self.image)
            job=dict(method='JFSE',dataset='mirflickr',fold=1)
            folder=root/'JFSE_mirflickr_fold1';folder.mkdir()
            write_json(folder/'results.json',dict(**job,complete=True,stage=1,protocol='1.1.3',input_sha256={str(feature):sha(feature)}))
            continuous_reference(job,root,[feature])
            np.save(feature,self.text)
            with self.assertRaises(ValueError):continuous_reference(job,root,[feature])

    def test_manifest_requires_requested_grid(self):
        j=dict(method='JFSE',dataset='mirflickr',fold=1)
        self.assertEqual(select_jobs(dict(complete=True,jobs=[j]),['JFSE'],['mirflickr'],[1]),[j])
        for manifest in [dict(complete=True,jobs=[j,j]),dict(complete=False,jobs=[j])]:
            with self.assertRaises(ValueError):select_jobs(manifest,['JFSE'],['mirflickr'],[1])
        with self.assertRaises(ValueError):select_jobs(dict(complete=True,jobs=[j]),['JFSE','MDVAE'],['mirflickr'],[1])

if __name__=='__main__':unittest.main()
