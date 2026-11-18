"""TensorFlow 设备使用当前进程可见编号。"""
import re
from tf_compat import tf

def session_config(device):
    if device != 'cpu' and not re.fullmatch(r'gpu:\d+', device):
        raise ValueError('device must be cpu or gpu:N')
    config = tf.ConfigProto(allow_soft_placement=False,
        intra_op_parallelism_threads=2, inter_op_parallelism_threads=2)
    if device == 'cpu':
        config.device_count['GPU'] = 0
    config.gpu_options.allow_growth = True
    return config

def verify_session_device(sess, device):
    name = '/device:CPU:0' if device == 'cpu' else '/device:GPU:'+device.split(':')[1]
    if not any(d.name == name for d in sess.list_devices()):
        raise RuntimeError('Requested TensorFlow device is unavailable: '+device)
    return {'requested': device, 'tensorflow_device': name}
