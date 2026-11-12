"""训练图文共同拟合中心/PCA/ITQ；测试只执行变换。"""
import numpy as np
class SharedITQ:
 def fit(self,image,text,bits,seed=2024,iterations=50):
  x=np.concatenate([image,text]).astype(np.float64)
  assert bits<=x.shape[1] and np.isfinite(x).all()
  self.mean=x.mean(0);x-=self.mean
  eig,v=np.linalg.eigh(x.T@x);self.projection=v[:,np.argsort(eig)[-bits:][::-1]]
  z=x@self.projection;rng=np.random.default_rng(seed)
  self.rotation=np.linalg.svd(rng.standard_normal((bits,bits)))[0]
  self.objectives=[]
  for _ in range(iterations):
   b=np.where(z@self.rotation>=0,1.,-1.);u,_,vt=np.linalg.svd(z.T@b);self.rotation=u@vt
   self.objectives.append(float(np.mean((b-z@self.rotation)**2)))
  return self
 def transform(self,x):return np.where((np.asarray(x)-self.mean)@self.projection@self.rotation>=0,1,-1).astype(np.int8)
 def save(self,path):np.savez_compressed(path,mean=self.mean,projection=self.projection,rotation=self.rotation,objectives=self.objectives)
