"""TF1 图模式接口；GPU 环境使用 TF2.15，旧 CPU 环境仍可导入。"""
import tensorflow as tensorflow

if int(tensorflow.__version__.split('.')[0]) >= 2:
    import tensorflow.compat.v1 as tf
    import tf_slim as slim
    tf.disable_v2_behavior()
    # 保持原 float32 计算精度，不启用 Ampere/Ada 默认 TF32 矩阵近似。
    tensorflow.config.experimental.enable_tensor_float_32_execution(False)
else:
    tf = tensorflow
    slim = tf.contrib.slim
