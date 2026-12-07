"""ZSDH_ACC 的 PyTorch float64 移植；逐式对应 utils/ZSDH_ACC.m。"""
import torch


def pinv(a):
    u,s,vh=torch.linalg.svd(a,full_matrices=False)
    tol=max(a.shape)*(torch.nextafter(s[0],torch.full_like(s[0],float('inf')))-s[0])
    inv=torch.where(s>tol,1/s,0.)
    return (vh.T*inv)@u.T


def fit(x1,x2,labels,attrs,bits,iterations=10,seed=2024,initial=None, gamma_w=1e4):
    """输入样本为行，属性按训练侧类别为行；保留作者离散 B/B1 更新。"""
    x1,x2,labels,attrs=[x.to(dtype=torch.float64) for x in (x1,x2,labels,attrs)]
    n,d1=x1.shape;d2=x2.shape[1];dim=attrs.shape[1]
    device=x1.device
    generator=torch.Generator(device=device).manual_seed(seed)
    rand=lambda *shape:torch.randn(*shape,generator=generator,device=device,dtype=torch.float64)
    gamma,mu,alpha,beta,theta=1e4,1e-3,1e4,1e3,1e-5
    if initial is None:
        # 保留作者未使用的初始 W 随机数消耗。
        rand(dim,d1);rand(dim,d2)
        t1,t2,p=rand(dim,1),rand(dim,1),rand(bits,dim)
        b1,b=torch.sign(rand(bits,n)),torch.sign(rand(bits,n))
    else:t1,t2,p,b1,b=[initial[k].clone().to(x1) for k in ('t1','t2','P','B1','B')]
    a=(labels@attrs/labels.sum(1,keepdim=True)).T
    x,y=x1.T,x2.T
    eye=lambda size:torch.eye(size,dtype=x.dtype,device=device)
    history=[]
    for _ in range(iterations):
        w1=pinv(x@x.T+gamma_w*eye(d1))@(x@(a-t1).T)
        w2=torch.linalg.solve(y@y.T+gamma_w*eye(d2),y@(a-t2).T)
        t1=(a-w1.T@x).mean(1,keepdim=True)
        t2=(a-w2.T@y).mean(1,keepdim=True)
        z1=pinv(mu*p.T@p+beta*eye(dim))@(beta*a@a.T+mu*p.T@b1@a.T)
        z=z1@pinv((beta+mu)*a@a.T)
        p=(mu*b1@a.T@z.T)@pinv(mu*z@a@a.T@z.T+gamma*eye(dim))
        # labels@labels.T 以结合律求积，避免物化 n*n 相似矩阵。
        q1=alpha*bits*(b@labels)@labels.T+mu*p@z@a+theta*b
        for _ in range(10):
            old=b1.clone()
            for k in range(bits):
                keep=torch.arange(bits,device=device)!=k
                b1[k]=torch.sign(q1[k]-alpha*(b[k]@b[keep].T)@b1[keep])
            if torch.linalg.vector_norm(b1-old)<1e-6*torch.linalg.vector_norm(old):break
        q=alpha*bits*(b1@labels)@labels.T+theta*b1
        for _ in range(10):
            old=b.clone()
            for k in range(bits):
                keep=torch.arange(bits,device=device)!=k
                b[k]=torch.sign(q[k]-alpha*(b1[k]@b1[keep].T)@b[keep])
            if torch.linalg.vector_norm(b-old)<1e-6*torch.linalg.vector_norm(old):break
        norm=torch.linalg.vector_norm
        objective=norm(a-w1.T@x-t1)+norm(a-w2.T@y-t2)+beta*norm(a-z@a)+mu*norm(b1-p@z@a)+theta*norm(b1-b)+gamma_w*(norm(w1)+norm(w2))+gamma*norm(p)
        if not torch.isfinite(objective):raise FloatingPointError('nonfinite ZSDH_ACC objective')
        history.append(float(objective))
    return dict(W1=w1,W2=w2,P=p,t1=t1,t2=t2,B1=b1,B=b,Z=z),history


class KernelMap:
    @classmethod
    def fit(cls,train,seed=2024,anchors=300):
        obj=cls();obj.mean=train.mean(0)
        x=train-obj.mean
        rng=torch.Generator(device=train.device).manual_seed(seed)
        obj.anchors=x[torch.randperm(len(x),generator=rng,device=x.device)[:anchors]]
        distances=torch.cdist(x,obj.anchors).square()
        obj.sigma=distances.mean()
        if obj.sigma<=0:raise ValueError('constant kernel training features')
        k=torch.exp(-distances/(2*obj.sigma));obj.center=k.mean(0)
        obj.residual=(k-obj.center).mean(0)
        return obj

    def transform(self,x):
        return torch.exp(-torch.cdist(x-self.mean,self.anchors).square()/(2*self.sigma))-self.center-self.residual

    def state(self):return vars(self)
