"""Use existing JSONL and fixed global rows; keep author training transforms."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

def read_records(base, dataset, expected_rows):
    base = Path(base)
    samples = [json.loads(line) for line in (base/'samples.jsonl').open(encoding='utf-8')]
    assert len(samples) == expected_rows
    assert all(s['row_index'] == i for i,s in enumerate(samples))
    texts = {}
    for line in (base/'texts.jsonl').open(encoding='utf-8'):
        record = json.loads(line)
        if dataset == 'nuswide' and not record['text_id'].endswith(':tags_1k'):
            continue
        if dataset == 'mirflickr' and not record['text_id'].endswith(':tags'):
            continue
        texts[record['text_id']] = record
    captions = []
    for sample in samples:
        records = [texts[k] for k in sample['text_ids'] if k in texts]
        assert all(t['sample_id'] == sample['sample_id'] for t in records)
        captions.append([t['text'] for t in records])
    return samples, captions

def author_dataset(method, samples, captions, labels, rows, seen, image_root, train=True):
    if method == 'KDPH':
        from dataset.transformer_dataset import Transformer_Dataset as Base
        from models.CLIP.simple_tokenizer import SimpleTokenizer
        extra = {'tokenizer': SimpleTokenizer(), 'maxWords':77}
    else:
        from dataset.base import BaseDataset as Base
        extra = {'maxWords':32}
    image_root = Path(image_root)
    assert all(captions[int(r)] for r in rows), 'Missing requested text records'
    targets = np.asarray(labels[rows][:, seen], dtype=np.float32)
    return Base(captions=[captions[int(r)] for r in rows],
                indexs=[str(image_root/samples[int(r)]['image_path']) for r in rows],
                labels=targets, is_train=train, imageResolution=224, **extra)

class EvalDataset(Dataset):
    """One raw image or one caption at a time; every caption contributes equally."""
    def __init__(self, base, modality):
        self.base, self.modality = base, modality
        self.mapping = [(i,j) for i,caps in enumerate(base.captions) for j in (range(len(caps)) if modality == 'text' else [0])]
    def __len__(self):
        return len(self.mapping)
    def __getitem__(self, index):
        row, caption_index = self.mapping[index]
        if self.modality == 'image':
            return self.base._load_image(row), row
        # A singleton caption removes random choice at inference, preserving the tokenizer.
        caps = self.base.captions[row]
        self.base.captions[row] = [caps[caption_index]]
        value = self.base._load_text(row)
        self.base.captions[row] = caps
        if isinstance(value, tuple):
            value = value[0]
        return value, row
