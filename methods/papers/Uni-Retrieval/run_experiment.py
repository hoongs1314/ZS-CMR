"""Uni-Retrieval 的本项目实验入口；不执行作者顶层运行脚本。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.runtime.runner import main

if __name__ == "__main__":
	main("Uni-Retrieval")
