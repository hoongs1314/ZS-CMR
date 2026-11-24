"""读取官方 fast tokenizer；仅在旧 tokenizers 上转换 BPE 合并对的 JSON 表示。"""
import json

from tokenizers import Tokenizer, __version__
from transformers import AutoTokenizer


def load_tokenizer(snapshot):
    options = dict(local_files_only=True, use_fast=True)
    if tuple(map(int, __version__.split(".")[:2])) <= (0, 19):
        with (snapshot / "tokenizer.json").open(encoding="utf-8") as stream:
            state = json.load(stream)
        merges = state["model"]["merges"]
        # 0.19 将一个 merge 读作以 ASCII 空格分隔的两个符号。保持顺序，即保持 BPE 优先级。
        if any(len(pair) != 2 or any(" " in symbol for symbol in pair) for pair in merges):
            raise ValueError("该 tokenizer 的 BPE merge 无法无损转换为 0.19 格式")
        state["model"]["merges"] = [" ".join(pair) for pair in merges]
        options["tokenizer_object"] = Tokenizer.from_str(json.dumps(state, ensure_ascii=False))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, **options)
    if not tokenizer.is_fast:
        raise ValueError("需要官方 Gemma fast tokenizer")
    return tokenizer
