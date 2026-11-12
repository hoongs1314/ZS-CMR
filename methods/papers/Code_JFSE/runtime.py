"""统一设备配置：默认物理 GPU 0，不设置 CUDA_VISIBLE_DEVICES。"""
import os
import re
import subprocess
from tf_compat import tf
from tensorflow.python.client import device_lib


def session_config(device):
    if device not in ('gpu:0', 'cpu'):
        raise ValueError('device must be gpu:0 or cpu')
    if device == 'gpu:0' and 'CUDA_VISIBLE_DEVICES' in os.environ:
        raise RuntimeError('Unset CUDA_VISIBLE_DEVICES to preserve physical GPU numbering')
    config = tf.ConfigProto(
        device_count={'GPU': 1 if device == 'gpu:0' else 0},
        allow_soft_placement=True,
        intra_op_parallelism_threads=2, inter_op_parallelism_threads=2)
    config.gpu_options.allow_growth = True
    if device == 'gpu:0':
        # 只创建第一张物理卡的上下文；编号 0 保持为 0，不使用环境变量重映射。
        config.gpu_options.visible_device_list = '0'
    return config


def verify_session_device(sess, device):
    """执行模型运算前核对 TensorFlow GPU 的 PCI 地址，禁止静默回退 CPU。"""
    if device == 'cpu':
        return {'requested': device, 'tensorflow_device': '/device:CPU:0'}
    gpus = [d for d in sess.list_devices() if d.device_type == 'GPU']
    if len(gpus) != 1 or not gpus[0].name.endswith('GPU:0'):
        raise RuntimeError('Expected exactly one TensorFlow GPU; check jfse_tf215_gpu environment')
    info = subprocess.check_output([
        'nvidia-smi', '--id=0', '--query-gpu=uuid,pci.bus_id,name',
        '--format=csv,noheader'], text=True).strip()
    uuid, bus, name = [x.strip() for x in info.split(',')]
    details = device_lib.list_local_devices(session_config=session_config(device))
    description = next(d.physical_device_desc for d in details
                       if d.device_type == 'GPU' and d.name.endswith('GPU:0'))
    selected_bus = re.search(r'pci bus id: ([0-9a-fA-F:.]+)', description)
    if selected_bus is None or selected_bus.group(1).lower()[-7:] != bus.lower()[-7:]:
        raise RuntimeError('TensorFlow GPU:0 does not match nvidia-smi physical GPU 0')
    return {'requested': device, 'physical_index': 0, 'uuid': uuid,
            'pci_bus_id': bus, 'name': name, 'tensorflow_device': gpus[0].name,
            'memory_growth': True}
