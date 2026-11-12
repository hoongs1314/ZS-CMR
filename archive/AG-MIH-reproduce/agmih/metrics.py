import numpy as np
import torch


def binary_code(continuous):
    return torch.where(continuous >= 0, 1, -1).to(torch.int8)


def hamming_sum(text_codes, image_codes):
    """式 (19)，返回 [query, database] 距离；使用浮点累加避免 int8 溢出。"""
    regions, bits = image_codes.shape[1:]
    return (regions * bits - text_codes.float() @ image_codes.float().sum(1).T) / 2


def average_precision(relevant):
    relevant = np.asarray(relevant, dtype=np.float64)
    count = relevant.sum()
    return float(((relevant.cumsum() / np.arange(1, len(relevant) + 1)) * relevant).sum() / count) if count else 0.0


def evaluate_distances(distances, query_labels, gallery_labels):
    # 稳定排序保持保存的数据库顺序；合成数据在生成时独立打乱，避免类别排序造成虚高。
    ranks = np.argsort(distances, axis=1, kind="stable")
    aps = [average_precision(gallery_labels[rank] == label) for label, rank in zip(query_labels, ranks)]
    return {"map_all": float(np.mean(aps)), "ap_per_query": aps,
            "queries": len(query_labels), "gallery": len(gallery_labels)}, ranks
