"""仅以本折5000条训练样本拟合词汇属性代理；不使用未见任务标签构造属性。"""
from collections import Counter
import re

import numpy as np

STOPWORDS = set("a an the and or of to in on at by for from with without is are was were be been being this that these those it its as into over under there here has have had some very".split())


def terms(records):
    return {word for record in records for word in re.findall(r"[a-z][a-z0-9_]*", record["text"].lower())
            if word not in STOPWORDS and len(word) > 1}


def fit_attributes(texts, train_rows, max_attributes=128, min_df=3, max_df_ratio=0.95):
    documents = [terms(texts[int(row)]) for row in train_rows]
    frequencies = Counter(word for document in documents for word in document)
    vocabulary = sorted((word for word, df in frequencies.items() if min_df <= df <= len(documents) * max_df_ratio),
                        key=lambda word: (-frequencies[word], word))[:max_attributes]
    if len(vocabulary) < 2:
        raise ValueError("训练文本可用属性词不足；检查文本来源或显式调整属性配置")
    attributes = np.array([[word in document for word in vocabulary] for document in documents], dtype=np.float32)
    metadata = {"method": "training_text_document_frequency_binary_proxy_v1", "vocabulary": vocabulary,
                "fit_rows": np.asarray(train_rows).tolist(), "max_attributes": max_attributes,
                "min_df": min_df, "max_df_ratio": max_df_ratio,
                "zero_attribute_training_samples": int((~attributes.any(1)).sum()),
                "document_frequencies": [frequencies[word] for word in vocabulary]}
    return attributes, metadata


def class_prototypes(attributes, text_features, seen_labels):
    """多标签样本分别参与每个已见类别的均值，输出软属性原型与文本均值。"""
    labels = np.asarray(seen_labels, dtype=np.float32)
    counts = labels.sum(0)
    if (counts == 0).any():
        raise ValueError("存在没有训练样本的已见类别")
    return labels.T @ attributes / counts[:, None], labels.T @ text_features / counts[:, None]
