"""TZSHML PyTorch float64 求解器；原 tzshml.py 保留为 NumPy 数值对照。"""
import numpy as np
import torch
from tzshml import Parameters, TZSHML as ReferenceIO

EPS = np.finfo(np.float64).eps


def pinv(a):
    u,s,vh=torch.linalg.svd(a,full_matrices=False)
    tol=max(a.shape)*(torch.nextafter(s[0],torch.full_like(s[0],float('inf')))-s[0])
    return (vh.T*torch.where(s>tol,1/s,0.))@u.T


def rsign(x,r):
    if not 1<=r<=x.shape[1]:raise ValueError('invalid active_bits')
    if r==x.shape[1]:return x.sign()
    out=torch.zeros_like(x)
    return out.scatter_(1,torch.argsort(x,dim=1,descending=True,stable=True)[:,:r],1.)


def sylvester(a,b,c):
    # AX+XB=C：在两个谱基底中解逐元素方程，避免巨大的 Kronecker 矩阵。
    # 此处更新矩阵由PSD/正对角项构成；残差失败即停止，不静默换目标。
    av,au=torch.linalg.eig(a)
    bv,bu=torch.linalg.eig(b)
    transformed=torch.linalg.solve(au,c.to(au.dtype)@bu)
    x=(au@(transformed/(av[:,None]+bv[None])))@torch.linalg.inv(bu)
    if x.imag.abs().max()>1e-6*max(1.,float(x.real.abs().max())):raise FloatingPointError('complex Sylvester solution')
    x=x.real
    residual=torch.linalg.vector_norm(a@x+x@b-c)/torch.linalg.vector_norm(c).clamp_min(1.)
    if not torch.isfinite(x).all() or residual>1e-6:raise FloatingPointError('Sylvester residual exceeds tolerance')
    return x


def kmeans(x,k,rng,max_iter=100):
    n=len(x)
    if not 1<=k<=n:raise ValueError('clusters exceed training samples')
    first=int(rng.integers(n));chosen={first};centers=[x[first].clone()]
    for _ in range(1,k):
        d=torch.cdist(x,torch.stack(centers)).square().min(1).values
        idx=int(rng.choice(n,p=(d/d.sum()).cpu().numpy())) if d.sum()>0 else next(i for i in range(n) if i not in chosen)
        chosen.add(idx);centers.append(x[idx].clone())
    centers=torch.stack(centers);previous=None
    for _ in range(max_iter):
        distances=torch.cdist(x,centers).square();labels=distances.argmin(1)
        counts=torch.bincount(labels,minlength=k)
        for empty in torch.nonzero(counts==0).flatten():
            costs=torch.where(counts[labels]>1,distances[torch.arange(n,device=x.device),labels],-torch.inf)
            idx=costs.argmax();counts[labels[idx]]-=1;labels[idx]=empty;counts[empty]=1
        if previous is not None and torch.equal(labels,previous):break
        previous=labels.clone();sums=torch.zeros_like(centers);sums.index_add_(0,labels,x)
        centers=sums/counts[:,None]
    return labels


def cluster_product(v,assignments,counts):
    out=torch.zeros_like(v)
    for labels,k in zip(assignments,counts):
        sums=torch.zeros((k,v.shape[1]),device=v.device,dtype=v.dtype)
        sums.index_add_(0,labels,v)
        out+=(k/sum(counts))*sums[labels]
    return out


class TZSHML(ReferenceIO):
    def __init__(self,parameters=None,device='cpu'):
        super().__init__(parameters)
        self.device=torch.device(device)

    def tensor(self,value):return torch.as_tensor(np.asarray(value),dtype=torch.float64,device=self.device)

    def _recover_torch(self,x1,x2,labels,xm1,xm2,ym,rng):
        p=self.parameters;c=labels.shape[1];x,y=x1.T,x2.T
        ll=(labels/labels.square().sum(1).clamp_min(1e-14).sqrt()[:,None]).T
        rand=lambda shape:self.tensor(rng.random(shape))
        w1,r1,w2,r2=rand((p.hidden_dim,x.shape[0])),rand((c,p.hidden_dim)),rand((p.hidden_dim,y.shape[0])),rand((c,p.hidden_dim))
        eye=lambda n:torch.eye(n,dtype=x.dtype,device=x.device)
        for _ in range(p.iterations):
            f1,f2=r1@w1@x,r2@w2@y
            u=torch.linalg.solve(2*p.alpha2*eye(c)+p.alpha1*(f1@f1.T+f2@f2.T),p.alpha2*(f1+f2)+p.alpha1*((f1@ll.T)@ll+(f2@ll.T)@ll))
            m1=torch.diag(1/(2*((r1@w1).square().sum(1)+EPS).sqrt()))
            m2=torch.diag(1/(2*((r2@w2).square().sum(1)+EPS).sqrt()))
            def update_w(r,z,m):
                inv=pinv(p.alpha1*r.T@u@u.T@r+p.alpha2*r.T@r)
                return sylvester(inv@(p.regularization*r.T@m@r),z@z.T,inv@(p.alpha1*r.T@(u@ll.T)@(ll@z.T)+p.alpha2*r.T@u@z.T))
            w1,w2=update_w(r1,x,m1),update_w(r2,y,m2)
            def update_r(w,z,m):
                inv=pinv(p.alpha1*u@u.T+p.alpha2*eye(c));ww=pinv(w@w.T)
                return sylvester(inv@(p.regularization*m),(w@z@z.T@w.T)@ww,inv@(p.alpha1*(u@ll.T)@(ll@z.T)@w.T+p.alpha2*u@z.T@w.T)@ww)
            r1,r2=update_r(w1,x,m1),update_r(w2,y,m2)
        prediction=(.5*xm1@w1.T@r1.T+.5*xm2@w2.T@r2.T).clamp_min(0)
        known=(ym!=-1).to(ym.dtype)
        relaxed=(p.alpha3*known*ym+p.alpha4*prediction)/(p.alpha3*known+p.alpha4)
        self.recovery_={k:v.cpu().numpy() for k,v in dict(W1=w1,R1=r1,W2=w2,R2=r2,prediction=prediction,relaxed=relaxed).items()}
        return (relaxed>.5).to(ym.dtype)

    @torch.no_grad()
    def fit(self,image,text,labels,class_embeddings,missing_image=None,missing_text=None,missing_labels=None,initial=None,assignments=None):
        p=self.parameters;rng=np.random.default_rng(p.seed)
        image,text,labels,attrs=map(self.tensor,(image,text,labels,class_embeddings))
        if not len(image) or len(image)!=len(text) or len(image)!=len(labels):raise ValueError('inconsistent rows')
        if attrs.shape[0]!=labels.shape[1] or not ((labels==0)|(labels==1)).all():raise ValueError('invalid labels/attributes')
        self.recovery_={}
        supplied=[v is not None for v in (missing_image,missing_text,missing_labels)]
        if any(supplied) and not all(supplied):raise ValueError('missing-label group is incomplete')
        if all(supplied) and len(missing_labels):
            m1,m2,ml=map(self.tensor,(missing_image,missing_text,missing_labels))
            if len(m1)!=len(m2) or len(m1)!=len(ml) or ml.shape[1]!=labels.shape[1]:raise ValueError('invalid missing-label dimensions')
            if not ((ml==-1)|(ml==0)|(ml==1)).all():raise ValueError('invalid missing-label values')
            recovered=self._recover_torch(image,text,labels,m1,m2,ml,rng)
            image,text,labels=torch.cat((image,m1)),torch.cat((text,m2)),torch.cat((labels,recovered))
        n,d1=image.shape;d2=text.shape[1];k=p.code_dimension
        if n<k:raise ValueError('training samples fewer than code dimension')
        if not all(torch.isfinite(v).all() for v in (image,text,labels,attrs)):raise ValueError('nonfinite training inputs')
        e=(labels@attrs)/(labels.sum(1,keepdim=True)+EPS)
        self.embedding_=e.cpu().numpy();self.labels_=labels.cpu().numpy()
        x,y,yn=image.T,text.T,labels.T
        eye=lambda n:torch.eye(n,dtype=x.dtype,device=x.device)
        if initial is None:
            rng.standard_normal((attrs.shape[1],attrs.shape[1]))
            u,s,_=torch.linalg.svd(self.tensor(rng.random((n,k))),full_matrices=False)
            v=np.sqrt(n*p.active_bits/k)*u[:,:k]
            state=dict(V=v,B=rsign(v,p.active_bits),W=self.tensor(rng.random((attrs.shape[1],k))),P1=self.tensor(rng.random((d1,k))),P2=self.tensor(rng.random((d2,k))),t1=torch.ones((1,k),dtype=x.dtype,device=x.device),t2=torch.ones((1,k),dtype=x.dtype,device=x.device))
        else:state={name:self.tensor(value).clone() for name,value in initial.items()}
        self.initial_={name:value.cpu().numpy().copy() for name,value in state.items()}
        groups=[kmeans(labels,count,rng) for count in p.clusters] if assignments is None else [torch.as_tensor(v,dtype=torch.long,device=x.device) for v in assignments]
        if len(groups)!=len(p.clusters):raise ValueError('cluster group count mismatch')
        self.assignments_=[v.cpu().numpy() for v in groups]
        invx=pinv((p.alpha8+p.alpha9)*x@x.T+p.regularization*eye(d1))
        invy=pinv((p.alpha8+p.alpha9)*y@y.T+p.regularization*eye(d2))
        inve=pinv(p.alpha5*e.T@e+p.regularization*eye(e.shape[1]))
        sx,sy=x.sum(1,keepdim=True),y.sum(1,keepdim=True)
        def similarity(v):return .5*yn.T@(yn@v)+.1*x.T@(x@v)+.1*y.T@(y@v)+.3*cluster_product(v,groups,p.clusters)
        self.history_=[]
        for step in range(p.iterations):
            v,b,w,p1,p2,t1,t2=[state[name] for name in ('V','B','W','P1','P2','t1','t2')]
            b=rsign(p.alpha7*v+p.alpha6*p.active_bits*similarity(v)+p.theta*n*p.active_bits/k,p.active_bits)
            vnum=p.alpha5*e@w+p.alpha9*(image@p1+text@p2+t1+t2)+p.alpha6*p.active_bits*similarity(b)
            v=vnum@pinv((p.alpha5+p.alpha7+p.alpha9)*eye(k)+p.alpha6*b.T@b)
            w=inve@(p.alpha5*e.T@v)
            p1=invx@(p.alpha8*sx@t1+p.alpha8*x@(text@p2)-p.alpha8*sx@t2+p.alpha9*x@v-p.alpha9*sx@t1)
            p2=invy@(p.alpha8*sy@t2+p.alpha8*y@(image@p1)-p.alpha8*sy@t1+p.alpha9*y@v-p.alpha9*sy@t2)
            t1=(p.alpha9*v-p.alpha9*image@p1+p.alpha8*image@p1-p.alpha8*text@p2+p.alpha8*t2).mean(0,keepdim=True)
            t2=(p.alpha9*v-p.alpha9*text@p2+p.alpha8*text@p2-p.alpha8*image@p1+p.alpha8*t1).mean(0,keepdim=True)
            state=dict(V=v,B=b,W=w,P1=p1,P2=p2,t1=t1,t2=t2)
            if not all(torch.isfinite(a).all() for a in state.values()):raise FloatingPointError('nonfinite TZSHML update')
            self.history_.append(dict(iteration=step+1,latent_norm=float(torch.linalg.vector_norm(v)),unique_training_codes=len(torch.unique(b,dim=0))))
        self.state_={name:value.cpu().numpy() for name,value in state.items()}
        return self

    @torch.no_grad()
    def encode(self,features,modality):
        projection,shift={'image':('P1','t1'),'text':('P2','t2')}[modality]
        raw=self.tensor(features)@self.tensor(self.state_[projection])-self.tensor(self.state_[shift])
        return (rsign(raw,self.parameters.active_bits)>0).to(torch.uint8).cpu().numpy()
