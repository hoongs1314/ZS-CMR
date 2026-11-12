"""Run one baseline/fold/seed/bit setting. Never select checkpoints on final queries."""
import argparse
import json
import logging
import os
from pathlib import Path
import random
import sys
import subprocess
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from integration.protocol import load_split, sha256, VERSION, evaluate
from integration.data import read_records, author_dataset
from integration.runtime import activate, author_args, build, guard_updates, train_epoch, checkpoint, encode

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','smoke','train','evaluate'])
    parser.add_argument('--method',required=True,choices=['IDGH','DPBE','DDSPH','KDPH'])
    parser.add_argument('--dataset',required=True,choices=['nuswide','coco2017','mirflickr'])
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--splits',type=Path,required=True)
    parser.add_argument('--image-root',type=Path,required=True)
    parser.add_argument('--clip-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fold',type=int,choices=[1,2,3],default=1)
    parser.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--bits',type=int,choices=[8,16,32,64,128],default=32)
    parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--eval-batch-size',type=int,default=64)
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--smoke-samples',type=int,default=16)
    parser.add_argument('--checkpoint',type=Path)
    opt = parser.parse_args()
    for key in ('base','splits','image_root','clip_path','output','checkpoint'):
        value = getattr(opt,key)
        if value is not None:
            setattr(opt,key,value.resolve())
    if opt.device.startswith('cuda') and os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('Use physical --device cuda:1 without CUDA_VISIBLE_DEVICES remapping')
    if opt.device.startswith('cuda') and (not torch.cuda.is_available() or int(opt.device.split(':')[1]) >= torch.cuda.device_count()):
        raise ValueError(f'Device unavailable: {opt.device}')
    if opt.output.exists() and opt.action != 'evaluate':
        raise FileExistsError(f'Choose a new output directory: {opt.output}')
    opt.output.mkdir(parents=True,exist_ok=opt.action == 'evaluate')
    logging.basicConfig(level=logging.INFO,handlers=[logging.StreamHandler(),logging.FileHandler(opt.output/'run.log',encoding='utf-8')])
    random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(opt.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Keep author side-effect files within the selected output, not source directories.
    os.chdir(opt.output)
    activate(opt.method)
    args = author_args(opt.method,opt.dataset,opt.bits)
    labels, split = load_split(opt.splits,opt.fold)
    samples, captions = read_records(opt.base,opt.dataset,len(labels))
    rows = split['train']
    for row in split['eligible']:
        assert captions[int(row)], f'Missing captions at row {row}'
        assert (opt.image_root/samples[int(row)]['image_path']).is_file(), f'Missing image row {row}'
    assert opt.clip_path.is_file(), 'Download original CLIP ViT-B/32 first'
    hashes = {str(p):sha256(p) for p in [opt.splits/'labels_task.npy',opt.splits/f'fold_{opt.fold}.npz',opt.splits/'classes.json',opt.base/'samples.jsonl',opt.base/'texts.jsonl',opt.clip_path]}
    expected = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    assert hashes[str(opt.clip_path)] == expected, 'Expected original OpenAI ViT-B/32 JIT checkpoint'
    args.clip_path = args.preload = str(opt.clip_path)
    args.save_dir = str(opt.output)
    args.device = opt.device
    args.nclass = args.n_classes = len(split['seen_columns'])
    args.n_bits = opt.bits
    args.train_num = len(rows)
    args.seed = opt.seed
    if opt.batch_size: args.batch_size = opt.batch_size
    if opt.epochs: args.epochs = opt.epochs
    args.num_workers = opt.workers
    from omegaconf import OmegaConf
    actual_args = {k:OmegaConf.to_container(v,resolve=True) if OmegaConf.is_config(v) else v for k,v in vars(args).items()}
    manifest = {'protocol':'1.1.1','scorer':VERSION,'options':{k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items()},
                'actual_author_arguments':actual_args,
                'git_commit':subprocess.check_output(['git','-C',str(Path(__file__).parent),'rev-parse','HEAD'],text=True).strip(),
                'hashes':hashes,'training_samples':5000,'uses_extra_validation_labels':False,
                'config_source':'author defaults with recorded necessary adapters',
                'epochs':args.epochs,'batch_size':args.batch_size,
                'text_policy':'author random caption in training; mean continuous hash outputs over all captions at evaluation; zero maps to +1',
                'author_sources':json.loads((Path(__file__).parent/'sources.json').read_text()),
                'torch':torch.__version__,'cuda':torch.version.cuda}
    (opt.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    train_data = author_dataset(opt.method,samples,captions,labels,rows,split['seen_columns'],opt.image_root,True)
    if opt.action == 'preflight':
        for index in range(min(4,len(train_data))):
            train_data[index]
        logging.info('PASS data alignment, files, training class isolation, tokenizer and transforms; no training executed')
        return
    if opt.action == 'smoke':
        # Cover every seen class for IDGH covariance estimation while keeping the check small.
        selected = set(range(min(opt.smoke_samples,len(rows))))
        for column in split['seen_columns']:
            selected.update(np.flatnonzero(labels[rows,column])[:2].tolist())
        train_data = Subset(train_data, sorted(selected))
        args.batch_size = min(opt.smoke_samples,len(train_data))
    loader = DataLoader(train_data,batch_size=args.batch_size,shuffle=True,num_workers=opt.workers,pin_memory=opt.device.startswith('cuda'))
    trainer = build(opt.method,args,loader,logging.getLogger(opt.method))
    counters = guard_updates(trainer)
    if opt.action == 'evaluate':
        if opt.checkpoint is None: parser.error('evaluate requires --checkpoint')
        state = torch.load(opt.checkpoint,map_location=opt.device,weights_only=False)
        old = state['manifest']
        for key in ('method','dataset','fold','seed','bits'):
            assert old['options'][key] == manifest['options'][key], f'Checkpoint mismatch: {key}'
        assert old['hashes'] == hashes, 'Checkpoint input hashes do not match'
        trainer.model.load_state_dict(state['model'])
    else:
        epochs = [0,32] if opt.action == 'smoke' and opt.method == 'IDGH' else ([0] if opt.action == 'smoke' else range(args.epochs))
        before = {k:v.detach().cpu().clone() for k,v in trainer.model.named_parameters() if 'hash' in k}
        for epoch in epochs:
            train_epoch(opt.method,trainer,epoch)
            if not all(torch.isfinite(p).all() for p in trainer.model.parameters()):
                raise FloatingPointError('Non-finite model parameters')
        changed = any(not torch.equal(before[k],v.detach().cpu()) for k,v in trainer.model.named_parameters() if k in before)
        assert changed, 'Hash parameters did not update'
        manifest['validation'] = dict(counters,hash_parameters_updated=changed)
        (opt.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        checkpoint(trainer,opt.output/('smoke.pt' if opt.action == 'smoke' else 'final.pt'),manifest)
    trainer.model.eval()
    # Reproduce posterior sampling independently of how many training batches ran.
    torch.manual_seed(opt.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(opt.seed)
    if opt.method == 'DPBE': trainer.sample()
    if opt.action == 'smoke':
        small = rows[:opt.smoke_samples]
        data = author_dataset(opt.method,samples,captions,labels,small,split['seen_columns'],opt.image_root,False)
        image = encode(opt.method,trainer,data,'image',opt.eval_batch_size,opt.workers)
        text = encode(opt.method,trainer,data,'text',opt.eval_batch_size,opt.workers)
        report = dict(counters,image_unique_codes=len(np.unique(image,axis=0)),text_unique_codes=len(np.unique(text,axis=0)),formal_result=False)
        (opt.output/'smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        if min(report['image_unique_codes'],report['text_unique_codes']) <= 1:
            raise RuntimeError('Collapsed smoke codes: inspect smoke.json before formal training')
        logging.info('SMOKE PASS %s',report)
        return
    codes = {}
    for group,key in [('q','query'),('g','gallery')]:
        data = author_dataset(opt.method,samples,captions,labels,split[key],split['seen_columns'],opt.image_root,False)
        for modality in ('image','text'):
            codes[group+modality[0]] = encode(opt.method,trainer,data,modality,opt.eval_batch_size,opt.workers)
    np.savez_compressed(opt.output/'codes.npz',**codes,query_rows=split['query'],gallery_rows=split['gallery'])
    evaluate(codes['qi'],codes['qt'],codes['gi'],codes['gt'],np.asarray(labels[split['query']],bool),np.asarray(labels[split['gallery']],bool),split['seen_columns'],split['unseen_columns'],opt.output)
    logging.info('Finished final model evaluation; no test-based checkpoint selection')

if __name__ == '__main__':
    main()
