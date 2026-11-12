"""整理已有 CLIP 文本缓存；仅文件读取与 NumPy 拷贝，不运行 BERT/CLIP。"""
import argparse
from pathlib import Path

from agmih.clip_import import import_cached_text
from agmih.gzsl_protocol import DATASETS, load_base, load_protocol, load_text_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True, help='可信的本项目 *_msih_v1 缓存')
    parser.add_argument('--output', type=Path, required=True, help='必须是尚不存在的新目录')
    parser.add_argument('--image-root', type=Path, help='同时检查全部候选原图路径存在性，不解码图片')
    args = parser.parse_args()
    bundles = [load_protocol(args.dataset, args.splits, fold) for fold in (1, 2, 3)]
    bundle = bundles[0]
    samples, texts = load_base(args.base, bundle)
    import_cached_text(args.source, args.output, bundle, samples, texts, args.image_root)
    load_text_features(args.output, bundle, samples)


if __name__ == '__main__':
    main()
