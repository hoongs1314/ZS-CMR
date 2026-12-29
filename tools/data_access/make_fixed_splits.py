"""只校验现有正式发行包 不再生成随机划分"""
import argparse
from .gzsl_v2 import validate_release
from tools.runtime.config import settings

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(validate_release(settings()["split_source"]))
