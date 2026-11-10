import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve_sylvester
from tzshml import Parameters,TZSHML,rsign,pinv,recover_labels,cluster_product,kmeans_labels
from preprocessing import KernelMap,make_missing_family
from gzsl_metrics import tie_aware_from_counts
from run_fixed_fold import validate_split

class PortTests(unittest.TestCase):
    def test_top_r_and_ties(self):
        x=np.array([[2.,2.,1.,0.],[-1.,-2.,-3.,-4.]])
        np.testing.assert_array_equal(rsign(x,2),[[1,1,0,0],[1,1,0,0]])
        self.assertEqual(Parameters().code_dimension,40)
        for d,r in [(8,1),(16,1),(32,2),(64,3),(128,6)]:
            self.assertEqual(Parameters(active_bits=r,sparsity=r/d).code_dimension,d)

    def test_label_objective_against_independent_optimizer(self):
        observed=np.array([[1.,0.,-1.],[-1.,1.,0.]])
        pred=np.array([[.1,.7,.8],[.3,.9,.5]])
        binary,z=recover_labels(observed,pred,2.,3.)
        mask=(observed!=-1)
        fun=lambda a:2*np.sum((mask*(observed-a.reshape(observed.shape)))**2)+3*np.sum((a.reshape(observed.shape)-pred)**2)
        result=minimize(fun,np.zeros(observed.size),method="BFGS",tol=1e-7)
        np.testing.assert_allclose(z,result.x.reshape(z.shape),atol=2e-7)
        np.testing.assert_array_equal(binary,z>.5)
        _,edge=recover_labels(np.array([[-1.]]),np.array([[.5]]))
        self.assertEqual(float(edge[0,0]),.5)

    def test_sylvester_and_pseudoinverse(self):
        rng=np.random.default_rng(1)
        a=rng.normal(size=(4,4));a=a.T@a+np.eye(4)
        b=rng.normal(size=(3,3));b=b.T@b+np.eye(3)
        c=rng.normal(size=(4,3))
        x=solve_sylvester(a,b,c)
        np.testing.assert_allclose(a@x+x@b,c,atol=1e-12)
        m=np.array([[1.,2.,3.],[2.,4.,6.]])
        np.testing.assert_allclose(m@pinv(m)@m,m,atol=1e-12)

    def test_cluster_factorization_and_empty_clusters(self):
        rng=np.random.default_rng(1)
        labels=kmeans_labels(np.zeros((12,3)),5,rng)
        self.assertEqual(len(np.unique(labels)),5)
        v=rng.normal(size=(12,4));one=np.eye(5)[labels]
        np.testing.assert_allclose(cluster_product(v,[labels],[5]),one@one.T@v,atol=1e-12)

    def test_kernel_fit_training_only(self):
        rng=np.random.default_rng(7);train=rng.normal(size=(50,8))
        kernel=KernelMap.fit(train,12)
        np.testing.assert_allclose(kernel.transform(train).mean(0),0,atol=1e-14)
        before=kernel.transform(train)
        kernel.transform(np.full((2,8),1e8))
        np.testing.assert_array_equal(before,kernel.transform(train))

    def test_missing_labels_counts_and_nested_samples(self):
        y=np.ones((100,10))
        family=make_missing_family(y)
        previous=set()
        for r,(complete,missing,observed) in family.items():
            self.assertTrue(previous.issubset(set(missing)))
            self.assertEqual(len(missing),round(100*r))
            self.assertEqual(int((observed==-1).sum()),round(observed.size*r))
            self.assertEqual(len(complete)+len(missing),100)
            previous=set(missing)

    def test_one_step_against_literal_dense_equations(self):
        rng=np.random.default_rng(55);n,d1,d2,c,k=18,5,6,3,4
        x1=rng.normal(size=(n,d1));x2=rng.normal(size=(n,d2))
        labels=(rng.random((n,c))>.5).astype(float);labels[:,0]=1
        attrs=rng.normal(size=(c,7))
        initial={key:rng.normal(size=shape) for key,shape in
                 dict(V=(n,k),B=(n,k),W=(7,k),P1=(d1,k),P2=(d2,k),t1=(1,k),t2=(1,k)).items()}
        initial["B"]=rsign(initial["B"],2)
        assignment=[np.arange(n)%2,np.arange(n)%3]
        p=Parameters(active_bits=2,sparsity=.5,iterations=1,clusters=(2,3))
        model=TZSHML(p).fit(x1,x2,labels,attrs,initial=initial,assignments=assignment)
        x,y=x1.T,x2.T
        e=(labels@attrs)/(labels.sum(1,keepdims=True)+np.finfo(float).eps)
        sm=.5*labels@labels.T+.1*x1@x1.T+.1*x2@x2.T
        for lab,count in zip(assignment,p.clusters):
            h=np.eye(count)[lab];sm+=.3*count/sum(p.clusters)*(h@h.T)
        v=initial["V"];b=rsign(v+2*sm@v+n*2/k,2)
        v=(e@initial["W"]+.1*(x1@initial["P1"]+x2@initial["P2"]+initial["t1"]+initial["t2"])+2*sm@b)@pinv(2.1*np.eye(k)+b.T@b)
        w=pinv(e.T@e+np.eye(7))@e.T@v
        en=np.ones((n,1));t1=initial["t1"];t2=initial["t2"]
        p1=pinv(1.1*x@x.T+np.eye(d1))@(x@en@t1+x@y.T@initial["P2"]-x@en@t2+.1*x@v-.1*x@en@t1)
        p2=pinv(1.1*y@y.T+np.eye(d2))@(y@en@t2+y@x.T@p1-y@en@t1+.1*y@v-.1*y@en@t2)
        t1=en.T@(.1*v-.1*x.T@p1+x.T@p1-y.T@p2+en@t2)/n
        t2=en.T@(.1*v-.1*y.T@p2+y.T@p2-x.T@p1+en@t1)/n
        for key,value in dict(B=b,V=v,W=w,P1=p1,P2=p2,t1=t1,t2=t2).items():
            np.testing.assert_allclose(model.state_[key],value,rtol=1e-10,atol=1e-10,err_msg=key)

    def test_both_stages_save_load_and_single_modality(self):
        rng=np.random.default_rng(3);n=64
        x=rng.normal(size=(n,8));y=x[:,:6]+rng.normal(size=(n,6))*.1
        labels=np.eye(3)[np.arange(n)%3];attrs=rng.normal(size=(3,5))
        complete,missing,observed=make_missing_family(labels,[.4])[.4]
        p=Parameters(active_bits=2,sparsity=.25,hidden_dim=5,clusters=(2,3),iterations=2)
        model=TZSHML(p).fit(x[complete],y[complete],labels[complete],attrs,
                            x[missing],y[missing],observed)
        for feat,modality in [(x,"image"),(y,"text")]:
            code=model.encode(feat,modality)
            self.assertTrue(np.isin(code,[0,1]).all());self.assertTrue((code.sum(1)==2).all())
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"model.npz";model.save(path);loaded=TZSHML.load(path)
            np.testing.assert_array_equal(model.encode(x,"image"),loaded.encode(x,"image"))
        self.assertEqual(len(model.history_),2)

    def test_tie_aware_score_enumeration(self):
        values=[]
        for order in itertools.permutations([1,1,0]):
            hits=np.array([1,*order,0],float)
            values.append(((np.cumsum(hits)/np.arange(1,6))*hits).sum()/3)
        out=tie_aware_from_counts(np.array([[1,3,1]]),np.array([[1,2,0]]),50)
        self.assertAlmostEqual(out[0,0],np.mean(values),places=14)

    def test_binary_conversion_is_hamming_order(self):
        rng=np.random.default_rng(8);q=rng.integers(0,2,(3,8));g=rng.integers(0,2,(7,8))
        distance=(q[:,None,:]!=g[None,:,:]).sum(2)
        np.testing.assert_array_equal((2*q-1)@(2*g-1).T,8-2*distance)

    def test_nine_fixed_splits(self):
        root=Path(r"E:\Master\文献阅读\阅读工作\数据集工具\gzsl_splits")
        if not root.exists():self.skipTest("本机固定数据未配置")
        for dataset in ("nuswide","coco2017","mirflickr"):
            labels=np.load(root/dataset/"labels_task.npy")
            for fold in (1,2,3):
                with np.load(root/dataset/f"fold_{fold}.npz") as f:
                    validate_split({k:f[k] for k in f.files},labels)

    def test_shared_evaluator_scopes_and_gallery_permutation(self):
        from gzsl_metrics import evaluate_direction_v11
        query=np.array([[1,-1],[1,1],[-1,1]],dtype=np.int8)
        gallery=np.array([[1,-1],[1,1],[-1,1],[1,1]],dtype=np.int8)
        ql=np.array([[1,0],[0,1],[1,1]])
        gl=np.array([[1,0],[0,1],[1,1],[1,0]])
        m,v=evaluate_direction_v11(query,gallery,ql,gl,[0],[1],"cpu",2)
        order=np.array([3,1,0,2])
        m2,v2=evaluate_direction_v11(query,gallery[order],ql,gl[order],[0],[1],"cpu",2)
        self.assertEqual(m,m2)
        self.assertEqual(m["pure_unseen"]["queries"],1)
        self.assertEqual(m["mixed_unseen_semantics"]["queries"],1)
        self.assertEqual(m["seen_semantics"]["queries"],2)
        self.assertEqual(m["unseen_semantics"]["queries"],2)
        for scope in v:np.testing.assert_allclose(v[scope],v2[scope],atol=1e-14)

    def test_invalid_sparse_dimension(self):
        with self.assertRaises(ValueError):
            Parameters(active_bits=2,sparsity=.3).code_dimension


if __name__=="__main__":unittest.main(verbosity=2)
