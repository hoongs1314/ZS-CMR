"""小规模CPU数学/梯度/保存恢复验证，不执行正式实验。"""
import importlib.util,json,sys,tempfile
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
 sys.path.insert(0,str(path.parent));s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(2);torch.manual_seed(19);rng=np.random.default_rng(19)
 jf=load('jf_port',ROOT/'methods/papers/Code_JFSE/torch_model.py')
 x,y=rng.normal(size=(5,6)),rng.normal(size=(5,6));labels=np.eye(3)[[0,0,1,2,2]]
 match=(labels[:,None]==labels[None]).all(-1).astype(float);match/=match.sum(1,keepdims=True);expected=0.
 for a,b in ((x,y),(y,x)):
  prob=softmax(a@(b/np.linalg.norm(b,axis=1,keepdims=True)).T,axis=1);expected+=(prob*np.log(1e-8+prob/(match+1e-8))).sum(1).mean()
 np.testing.assert_allclose(jf.cmpm(*map(torch.tensor,(x,y,labels))).item(),expected,rtol=1e-12)
 v=torch.ones(3,requires_grad=True);jf.Reverse.apply(v,.4).sum().backward();torch.testing.assert_close(v.grad,torch.full((3,),-.4))
 model=jf.JFSE(6,3,12);opts=model.optimizers()
 batch=dict(real=[torch.rand(4,6),torch.rand(4,6)],attrs=torch.rand(4,6),labels=torch.eye(4),noise=[torch.rand(4,3),torch.rand(4,3)],unseen_attrs=torch.rand(4,6),unseen_labels=torch.eye(4),unseen_noise=[torch.rand(4,3),torch.rand(4,3)],reversal=.5,beta=1.,gamma=.1,cycle=1.)
 d=model.discriminators[0];middle=torch.rand(4,6,requires_grad=True);grad=torch.autograd.grad(d(torch.cat((middle,batch['attrs']),1)).sum(),middle,create_graph=True)[0]
 assert torch.autograd.grad((grad.norm(dim=1)-1).square().mean(),d[0].weight)[0].abs().sum()>0
 groups=dict(discriminator=model.discriminators,generator=model.generators,regressor=model.regressors,domain=model.domain)
 before={k:[p.detach().clone() for p in m.parameters()] for k,m in groups.items()}
 for k,opt in opts.items():assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in groups[k].parameters()}
 model.step(batch,opts)
 for k,m in groups.items():
  assert any(not torch.equal(a,b) for a,b in zip(before[k],m.parameters()))
  assert all(int(opts[k].state[p]['step'])==(5 if k=='discriminator' else 1) for p in m.parameters())
 with tempfile.TemporaryDirectory() as td:
  path=Path(td)/'model.pt';torch.save(dict(model=model.state_dict(),opts={k:o.state_dict() for k,o in opts.items()}),path)
  state=torch.load(path,weights_only=False);copy=jf.JFSE(6,3,12);copy.load_state_dict(state['model']);co=copy.optimizers()
  for k,o in co.items():o.load_state_dict(state['opts'][k])
  torch.manual_seed(77);model.step(batch,opts);torch.manual_seed(77);copy.step(batch,co)
  for a,b in zip(model.parameters(),copy.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
 ref=load('tzshml',ROOT/'methods/papers/TZSHML/tzshml.py');tz=load('tz_port',ROOT/'methods/papers/TZSHML/torch_solver.py')
 x=rng.normal(size=(16,5));y=rng.normal(size=(16,4));l=np.eye(3)[np.arange(16)%3];a=rng.normal(size=(3,6));params=ref.Parameters(active_bits=2,sparsity=.5,iterations=3,hidden_dim=2,clusters=(2,3))
 r=ref.TZSHML(params).fit(x,y,l,a);t=tz.TZSHML(params).fit(x,y,l,a,initial=r.initial_,assignments=r.assignments_)
 for k,v in r.state_.items():np.testing.assert_allclose(v,t.state_[k],rtol=1e-7,atol=1e-8)
 np.testing.assert_array_equal(r.encode(x,'image'),t.encode(x,'image'))
 m=rng.normal(size=(5,5));n=rng.normal(size=(5,4));ml=np.eye(3)[np.arange(5)%3];ml[:,0]=-1
 r._recover(x,y,l,m,n,ml,np.random.default_rng(4));t._recover_torch(*map(t.tensor,(x,y,l,m,n,ml)),np.random.default_rng(4))
 for k,v in r.recovery_.items():np.testing.assert_allclose(v,t.recovery_[k],rtol=1e-6,atol=1e-6)
 with tempfile.TemporaryDirectory() as td:
  path=Path(td)/'model.npz';t.save(path);restored=tz.TZSHML.load(path);np.testing.assert_array_equal(t.encode(x,'image'),restored.encode(x,'image'))
 zs=load('zs_port',ROOT/'methods/papers/ZSDH_ACC/torch_solver.py');bits=4
 initial=dict(t1=rng.normal(size=(6,1)),t2=rng.normal(size=(6,1)),P=rng.normal(size=(bits,6)),B1=np.sign(rng.normal(size=(bits,len(x)))),B=np.sign(rng.normal(size=(bits,len(x)))))
 state,hist=zs.fit(*map(torch.tensor,(x,y,l,a)),bits,iterations=3,initial={k:torch.tensor(v) for k,v in initial.items()})
 # 显式n*n相似矩阵与逐坐标删行，对照结合律优化及更新顺序。
 t1,t2,p,b1,b=[initial[k].copy() for k in ('t1','t2','P','B1','B')];aa=(l@a/l.sum(1,keepdims=True)).T;xx,yy=x.T,y.T;sim=l@l.T
 for _ in range(3):
  w1=ref.pinv(xx@xx.T+1e4*np.eye(x.shape[1]))@xx@(aa-t1).T;w2=np.linalg.solve(yy@yy.T+1e4*np.eye(y.shape[1]),yy@(aa-t2).T)
  t1=(aa-w1.T@xx).mean(1,keepdims=True);t2=(aa-w2.T@yy).mean(1,keepdims=True)
  z=ref.pinv(.001*p.T@p+1e3*np.eye(6))@(1e3*aa@aa.T+.001*p.T@b1@aa.T)@ref.pinv(1000.001*aa@aa.T)
  p=(.001*b1@aa.T@z.T)@ref.pinv(.001*z@aa@aa.T@z.T+1e4*np.eye(6))
  for target,other,q in ((b1,b,1e4*bits*b@sim+.001*p@z@aa+1e-5*b),(b,b1,None)):
   if q is None:q=1e4*bits*other@sim+1e-5*other
   for _ in range(10):
    old=target.copy()
    for k in range(bits):target[k]=np.sign(q[k]-1e4*other[k]@np.delete(other,k,axis=0).T@np.delete(target,k,axis=0))
    if np.linalg.norm(target-old)<1e-6*np.linalg.norm(old):break
 for k,v in dict(W1=w1,W2=w2,P=p,t1=t1,t2=t2,B1=b1,B=b,Z=z).items():np.testing.assert_allclose(v,state[k].numpy(),rtol=1e-7,atol=1e-8)
 print(json.dumps(dict(passed=['JFSE CMPM GRL GP optimizer groups/order checkpoint resume','TZSHML numerical parity recovery encode serialization','ZSDH numerical parity discrete coordinate updates'],torch=torch.__version__,scope='synthetic CPU; no formal training')))
if __name__=='__main__':main()
