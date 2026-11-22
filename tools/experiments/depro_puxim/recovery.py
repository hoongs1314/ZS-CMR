"""仅保存运行恢复状态，不改变网络、采样、损失或评价。"""
import os
import random

import numpy as np
import torch


def save_recovery(path, model, optimizer, scheduler, rng, next_epoch, identity, device):
	payload = {
		'parameters': { n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad },
		'buffers': { n: b.detach().cpu() for n, b in model.named_buffers() }, 'optimizer': optimizer.state_dict(),
		'scheduler': None if scheduler is None else scheduler.state_dict(), 'rng': rng.bit_generator.state,
		'numpy': np.random.get_state(), 'python': random.getstate(), 'torch': torch.get_rng_state(),
		'cuda': torch.cuda.get_rng_state(device) if str(device).startswith('cuda') else None, 'next_epoch': next_epoch,
		'identity': identity
	}
	temp = path.with_suffix('.tmp')
	with temp.open('wb') as f: torch.save(payload, f);f.flush();os.fsync(f.fileno())
	os.replace(temp, path)


def restore_recovery(path, model, optimizer, scheduler, rng, identity, device):
	# 本次运行自行保存的恢复文件包含 NumPy 随机状态。
	state = torch.load(path, map_location='cpu', weights_only=False)
	assert state['identity'] == identity, 'Recovery identity mismatch'
	names = { n for n, p in model.named_parameters() if p.requires_grad }
	assert names == set(state['parameters']), 'Trainable parameter mismatch'
	model.load_state_dict({ **state['parameters'], **state['buffers'] }, strict = False)
	optimizer.load_state_dict(state['optimizer'])
	if scheduler is not None: scheduler.load_state_dict(state['scheduler'])
	rng.bit_generator.state = state['rng'];
	np.random.set_state(state['numpy']);
	random.setstate(state['python']);
	torch.set_rng_state(state['torch'])
	if state['cuda'] is not None: torch.cuda.set_rng_state(state['cuda'], device)
	return state['next_epoch']
