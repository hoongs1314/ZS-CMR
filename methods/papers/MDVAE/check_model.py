"""核验概率损失、跨模态头、完整反向链路与实际环境。"""
import json
import platform
from pathlib import Path
import numpy as np
import scipy
import torch
from torch.distributions import Normal, kl_divergence
from mdvae_model import MDVAE, kl
from data_gzsl import Dataset, sha

torch.set_num_threads(2);torch.manual_seed(2024);torch.cuda.set_device(0)
q=(torch.randn(7,9),torch.randn(7,9));p=(torch.randn(7,9),torch.randn(7,9))
expected=kl_divergence(Normal(q[0],(q[1]/2).exp()),Normal(p[0],(p[1]/2).exp())).sum(1).mean()
assert torch.allclose(kl(q,p),expected,atol=1e-5)
assert torch.allclose(kl(q,q),torch.tensor(0.0),atol=1e-6)
# 不同模态维度验证两个额外输出头确实朝向正确的模态。
m=MDVAE(5,input_dims=(13,17),latent=8,specific=6).cuda(0)
loss=m(torch.randn(8,13,device='cuda:0'),torch.randn(8,17,device='cuda:0'),torch.arange(8,device='cuda:0')%5)
loss['total'].backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
d=Dataset('mirflickr',1);rng=np.random.default_rng(2024)
x,y,t,partners=d.paired(d.train[:64],rng)
m=MDVAE(len(d.seen)).cuda(0);optimizer=torch.optim.Adam(m.parameters(),lr=0.0002,betas=(.5,.999))
before={n:p.detach().clone() for n,p in m.named_parameters()}
loss=m(torch.tensor(x,device='cuda:0'),torch.tensor(y,device='cuda:0'),torch.tensor(t,device='cuda:0'))
assert all(torch.isfinite(v) for v in loss.values());loss['total'].backward()
grads={n:sum(float(p.grad.abs().sum()) for p in mod.parameters()) for n,mod in m.named_children()}
assert all(v>0 for v in grads.values());optimizer.step()
assert all(torch.isfinite(p).all() for p in m.parameters())
weight=Path('/home/gmn/codes/ZS-CMR/methods/papers/MSIH/feature_prep/weights/ViT-B-16.pt')
digest=sha(weight)
assert digest=='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
out=dict(complete=True,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,
         device='cuda:0',gpu=torch.cuda.get_device_name(0),kl_reference=True,unequal_modality_dimensions=True,
         real_batch_loss={k:float(v.detach()) for k,v in loss.items()},gradients=grads,
         clip_weight=str(weight),clip_weight_sha256=digest,peak_cuda_allocated_mb=torch.cuda.max_memory_allocated()/2**20)
Path('environment_validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
