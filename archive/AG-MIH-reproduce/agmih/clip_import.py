"""复用可信的本项目 MSIH 缓存，仅复制文本向量；不加载编码器。"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .gzsl_protocol import digest, read_json, require, save_json

CLIP_SHA = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'


def check_source(meta, report, bundle):
    n = len(bundle['split']['eligible'])
    # 基础工具使用 coco，任务入口使用 coco2017；年份由下面的完整来源/划分指纹锁定。
    names = (bundle['dataset'], 'coco') if bundle['dataset'] == 'coco2017' else (bundle['dataset'],)
    require(meta['dataset'] in names, 'CLIP 缓存数据集不匹配')
    require(meta['weight_sha256'] == CLIP_SHA, 'CLIP 权重版本不匹配')
    require(meta['base_sha256'] == bundle['base_sha256'], 'CLIP 基础数据指纹不匹配')
    expected = {k: v for k, v in bundle['sha256'].items() if k != 'report.json'}
    require(meta['split_sha256'] == expected, 'CLIP 固定划分指纹不匹配')
    require(meta['precision'] == 'float32' and meta['global_features'] == 'raw CLIP encode outputs',
            'CLIP 特征精度或归一化约定不匹配')
    require(meta['text_kind'] == bundle['protocol']['text_kind'], 'CLIP 文本来源不匹配')
    require(meta['multiple_texts'] == 'mean of independently encoded records', '多文本聚合方式不匹配')
    require(meta['eligible_count'] == n and report['status'] == 'complete'
            and report['selected'] == n and report['eligible'] == n
            and report['processed'] + report['reused'] == n, 'CLIP 缓存未完整完成')


def text_vector(record, sample, label, texts):
    require(record['row_index'] == sample['row_index'] and record['sample_id'] == sample['sample_id'],
            '缓存样本行号或 ID 不匹配')
    vector = record['text_feat']
    require(isinstance(vector, np.ndarray) and vector.shape == (1, 512)
            and vector.dtype == np.float32 and np.isfinite(vector).all(), '文本向量格式或数值无效')
    require(np.array_equal(record['label'], label[None, :]), '缓存任务标签不匹配')
    expected = [item['text_id'] for item in texts]
    require(len(record['text_ids']) == len(expected) and set(record['text_ids']) == set(expected),
            '缓存未覆盖该样本全部指定文本')
    truncated = record['truncated_text_ids']
    require(len(truncated) == len(set(truncated)) and set(truncated).issubset(expected), '截断文本 ID 无效')
    return vector[0]


def import_cached_text(source, output, bundle, samples, texts, image_root=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(source != output and source not in output.parents, '输出必须独立于原缓存目录')
    source_names = ('metadata.json', 'report.json', 'manifest.jsonl')
    source_hashes = {name: digest(source / name) for name in source_names}
    meta, report = read_json(source / 'metadata.json'), read_json(source / 'report.json')
    check_source(meta, report, bundle)
    rows = bundle['split']['eligible']
    entries = {}
    with (source / 'manifest.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line)
            row = item['row_index']
            require(row in samples and row not in entries, 'manifest 行号缺失、重复或不属于候选集')
            require(item['sample_id'] == samples[row]['sample_id'], 'manifest 样本 ID 不匹配')
            path = (source / item['feature_path']).resolve()
            require(source in path.parents and path.is_file(), 'manifest 特征路径越界或文件缺失')
            entries[row] = path
    require(set(entries) == set(rows.tolist()), 'manifest 未覆盖全部固定候选样本')
    if image_root is not None:
        image_root = Path(image_root)
        for row in rows:
            require((image_root / samples[int(row)]['image_path']).is_file(), f'原图缺失：{row}')
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / 'report.json', {'status': 'running', 'sample_count': len(rows)})
    features = np.lib.format.open_memmap(output / 'text.npy', mode='w+', dtype=np.float32, shape=(len(rows), 512))
    counts = np.empty(len(rows), dtype=np.int64)
    truncated = 0
    try:
        with (output / 'source_records.jsonl').open('w', encoding='utf-8') as ledger:
            for position, r in enumerate(rows):
                row = int(r)
                # 本项目生成的 NPY 字典包含 pickle，只接收已确认来源的本地缓存。
                raw = entries[row].read_bytes()
                record = np.load(io.BytesIO(raw), allow_pickle=True).item()
                features[position] = text_vector(record, samples[row], bundle['labels'][row], texts[row])
                counts[position] = len(record['text_ids'])
                truncated += len(record['truncated_text_ids'])
                ledger.write(json.dumps({'row_index': row, 'sample_id': samples[row]['sample_id'],
                    'feature_path': str(entries[row].relative_to(source)),
                    'sha256': hashlib.sha256(raw).hexdigest()}, ensure_ascii=False) + '\n')
                if (position + 1) % 10000 == 0:
                    print(f'{bundle["dataset"]}: {position + 1}/{len(rows)} copied', flush=True)
        features.flush()
        del features
        require(source_hashes == {name: digest(source / name) for name in source_names}, '导入期间源元数据发生变化')
        np.save(output / 'rows.npy', rows, allow_pickle=False)
        np.save(output / 'sample_ids.npy', np.asarray([samples[int(r)]['sample_id'] for r in rows]), allow_pickle=False)
        np.save(output / 'text_counts.npy', counts, allow_pickle=False)
        files = ('text.npy', 'rows.npy', 'sample_ids.npy', 'text_counts.npy', 'source_records.jsonl')
        metadata = {
            'status': 'complete', 'dataset': bundle['dataset'], 'text_dim': 512,
            'split_sha256': bundle['sha256'], 'sources_sha256': bundle['base_sha256'],
            'text_kind': bundle['protocol']['text_kind'], 'encoder': 'OpenAI CLIP ViT-B/16 frozen',
            'source_signature': meta, 'source_files_sha256': source_hashes,
            'importer_sha256': digest(Path(__file__)),
            'pooling': 'existing raw CLIP EOT global vector; mean all records per image',
            'normalization': 'none; exact float32 copy', 'max_length': 77,
            'truncated_records': truncated, 'sample_count': len(rows),
            'text_record_count': int(counts.sum()),
            'files_sha256': {name: digest(output / name) for name in files}}
        save_json(output / 'report.json', {'status': 'complete', 'sample_count': len(rows),
            'source_directory': str(source), 'image_root': str(image_root) if image_root else None,
            'image_check': 'all candidate paths exist; pixels not decoded' if image_root else 'not checked',
            'text_record_count': int(counts.sum()), 'truncated_records': truncated})
        save_json(output / 'metadata.json', metadata)
    except Exception as error:
        save_json(output / 'report.json', {'status': 'failed', 'error': str(error)})
        raise
    print(f'{bundle["dataset"]}: complete -> {output}', flush=True)
    return metadata
