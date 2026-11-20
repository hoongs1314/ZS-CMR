"""PuXIM 的本项目实验入口；不执行作者顶层运行脚本。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
# 当前入口由公共 runner 构造 PuXIM 的训练命令；模型和损失实现在本目录 model_ml.py。
from tools.runtime.runner import main

if __name__ == "__main__":
	main("PuXIM")
