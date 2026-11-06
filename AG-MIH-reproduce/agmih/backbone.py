"""原文 [41] 对应 Inception v3，Mixed_7c 输出为 8×8×2048。"""
import torch
from torch import nn

from .model import feature_map_to_instances


class InceptionV3Regions(nn.Module):
    def __init__(self, pretrained=False, weights_path=None):
        super().__init__()
        from torchvision.models import inception_v3, Inception_V3_Weights
        from torchvision.models.feature_extraction import create_feature_extractor

        weights = Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
        # 配套官方图像归一化；本地权重加载与评价重建也需保留此输入变换。
        network = inception_v3(weights=weights, init_weights=False, transform_input=True)
        if weights_path:
            network.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.extractor = create_feature_extractor(network, return_nodes={"Mixed_7c": "regions"})

    def forward(self, images):
        return feature_map_to_instances(self.extractor(images)["regions"])


def image_transform():
    # 原文未给预处理细节；采用官方 ImageNet 权重的确定性预处理。
    from torchvision.models import Inception_V3_Weights
    return Inception_V3_Weights.IMAGENET1K_V1.transforms()
