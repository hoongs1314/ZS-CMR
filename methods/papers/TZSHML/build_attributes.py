"""由已提供的文本格式词向量生成类别向量。缺词显式报错，不填随机向量。"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from run_fixed_fold import sha


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--classes", type = Path, required = True)
	p.add_argument("--vectors", type = Path, required = True, help = "例如 GloVe 300维文本文件")
	p.add_argument("--output", type = Path, required = True)
	p.add_argument("--aliases", type = Path, help = "可选：类别名到词列表的 JSON，明确记录人工映射")
	a = p.parse_args()
	if a.output.exists(): raise FileExistsError(a.output)
	classes = json.loads(a.classes.read_text(encoding = "utf-8"))
	names = [entry["name"] for entry in classes["columns"]]
	aliases = json.loads(a.aliases.read_text(encoding = "utf-8")) if a.aliases else { }
	tokens = { name: aliases.get(name, re.split(r"[ _-]+", name.lower())) for name in names }
	needed = { word for words in tokens.values() for word in words }
	found = { }
	with a.vectors.open(encoding = "utf-8") as f:
		for line in f:
			word, _, rest = line.rstrip().partition(" ")
			if word in needed: found[word] = np.fromstring(rest, sep = " ", dtype = np.float64)
	missing = needed - found.keys()
	if missing: raise ValueError("词向量缺词，需要明确 aliases 映射: " + ", ".join(sorted(missing)))
	embeddings = np.stack([np.stack([found[w] for w in tokens[name]]).mean(0) for name in names])
	if not np.isfinite(embeddings).all(): raise ValueError("词向量包含非有限数")
	a.output.parent.mkdir(parents = True, exist_ok = True)
	np.savez_compressed(
		a.output, embeddings = embeddings, class_names = np.asarray(names),
		metadata = json.dumps(
			dict(
				vector_source = str(a.vectors), source_sha256 = sha(a.vectors),
				classes_sha256 = sha(a.classes), tokens = tokens, aggregation = "arithmetic_mean"
				), ensure_ascii = False
			)
		)
	print(embeddings.shape)


if __name__ == "__main__": main()
