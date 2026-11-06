"""冻结 BERT 独立编码全部候选文本；保留全部 caption 后按图像均值聚合。"""
import argparse
from pathlib import Path

import numpy as np
import torch

from agmih.gzsl_protocol import DATASETS, load_protocol, load_base, digest, save_json
from agmih.runtime import cuda_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="已下载的 Hugging Face BERT 模型与 tokenizer 目录")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=32, help="同时处理的文本记录数")
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    device = cuda_device(args.device)
    if args.batch_size < 1 or args.max_length < 3:
        raise ValueError("batch-size/max-length 无效")
    bundle = load_protocol(args.dataset, args.splits, 1)
    samples, texts = load_base(args.base, bundle)
    from transformers import AutoTokenizer, AutoModel
    model_path = Path(args.model)
    if not model_path.is_dir():
        raise ValueError("请提供已下载的本地 BERT 目录；本脚本不自动下载")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    encoder = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True).to(device).eval()
    encoder.requires_grad_(False)
    if encoder.config.model_type != "bert" or args.max_length > encoder.config.max_position_embeddings:
        raise ValueError("该提取入口使用 BERT，或 max-length 超出模型上下文")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = bundle["split"]["eligible"]
    text_dim = encoder.config.hidden_size
    features = np.lib.format.open_memmap(args.output / "text.npy", mode="w+", dtype=np.float32, shape=(len(rows), text_dim))
    features[:] = 0
    counts = np.zeros(len(rows), dtype=np.int64)
    truncated = 0
    pending = []

    def encode_batch(records):
        nonlocal truncated
        strings = [item[1] for item in records]
        lengths = [len(tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in strings]
        truncated += sum(length > args.max_length for length in lengths)
        batch = tokenizer(strings, padding=True, truncation=True, max_length=args.max_length,
                          return_special_tokens_mask=True, return_tensors="pt")
        special = batch.pop("special_tokens_mask").to(device)
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            hidden = encoder(**batch).last_hidden_state
            valid = batch["attention_mask"].bool() & ~special.bool()
            if not valid.any(1).all():
                raise ValueError("文本未产生有效词元；不静默删除固定候选样本")
            embedded = (hidden * valid[..., None]).sum(1) / valid.sum(1)[:, None]
        embedded = embedded.float().cpu().numpy()
        if not np.isfinite(embedded).all():
            raise FloatingPointError("文本特征含 NaN/Inf")
        for (position, _), vector in zip(records, embedded):
            features[position] += vector
            counts[position] += 1

    for position, row in enumerate(rows):
        for record in texts[int(row)]:
            pending.append((position, record["text"]))
            if len(pending) == args.batch_size:
                encode_batch(pending)
                pending.clear()
        if (position+1) % 1000 == 0:
            print(f"Queued {position+1}/{len(rows)} images", flush=True)
    if pending:
        encode_batch(pending)
    if (counts == 0).any():
        raise ValueError("候选样本缺少编码文本")
    features[:] /= counts[:, None]
    features.flush()
    np.save(args.output / "rows.npy", rows)
    np.save(args.output / "sample_ids.npy", np.asarray([samples[int(r)]["sample_id"] for r in rows]))
    np.save(args.output / "text_counts.npy", counts)
    model_files = {str(p.relative_to(model_path)): digest(p) for p in model_path.rglob("*")
                   if p.is_file() and p.suffix in (".json", ".txt", ".safetensors")}
    save_json(args.output / "metadata.json", {
        "status": "complete", "dataset": args.dataset, "text_dim": text_dim,
        "split_sha256": bundle["sha256"], "sources_sha256": bundle["base_sha256"],
        "text_kind": bundle["protocol"]["text_kind"], "encoder": "BERT frozen",
        "model_files_sha256": model_files, "torch": torch.__version__,
        "pooling": "last hidden state; mean non-special valid tokens; mean all records per image",
        "max_length": args.max_length, "truncated_records": truncated,
        "sample_count": len(rows), "text_record_count": int(counts.sum()),
        "files_sha256": {name: digest(args.output / name) for name in ("text.npy", "rows.npy", "sample_ids.npy", "text_counts.npy")}})
    print(f"Completed text features: {args.output}", flush=True)


if __name__ == "__main__":
    main()
