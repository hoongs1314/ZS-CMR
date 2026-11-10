"""只运行小矩阵 GPU 自检；JFSE 仅构图，绝不执行模型前向或优化步骤。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from tf_compat import tf, tensorflow
from runtime import session_config, verify_session_device
import train as author


def check_graph(num_classes):
    with tf.Graph().as_default(), tf.device('/GPU:0'):
        params = author.ModelParams()
        params.visual_feats_dim = params.word_vecs_dim = params.attributes_dim = 512
        params.num_classes = num_classes
        params.enable_zero_shot = True
        params.beta_da, params.gamma_adv, params.lambda_cyc = 0.0001, 0.01, 0.1
        original_iter = author.DataIter
        author.DataIter = lambda batch_size: None
        try:
            model = author.CrossModal(params)
        finally:
            author.DataIter = original_iter
        groups = [('D', model.loss_D, model.dis_img_vars + model.dis_txt_vars),
                  ('G', model.loss_G, model.gen_img_vars + model.gen_txt_vars),
                  ('R', model.loss_Re, model.re_img_vars + model.re_txt_vars),
                  ('M', model.loss_domain, model.dc_vars)]
        result = {}
        for name, loss, variables in groups:
            assert variables and all(g is not None for g in tf.gradients(loss, variables)), name
            tf.train.AdamOptimizer(1e-4, beta1=0.5).minimize(loss, var_list=variables)
            result[name] = len(variables)
        for loss in (model.loss_da_unseen, model.loss_adv_unseen, model.loss_cyc_unseen):
            assert all(g is not None for g in tf.gradients(
                loss, model.gen_img_vars + model.gen_txt_vars + model.re_img_vars + model.re_txt_vars))
        # 到此仅构建模型、梯度和优化器图，没有会话或变量初始化。
        return {'num_classes': num_classes, 'variable_groups': result,
                'unseen_shapes': [model.gen_img_unseen.shape.as_list(), model.gen_txt_unseen.shape.as_list()],
                'status': 'graph_and_gradient_connectivity_passed_no_execution'}


def run():
    config = session_config('gpu:0')
    config.allow_soft_placement = False
    config.log_device_placement = True
    with tf.Graph().as_default():
        with tf.device('/GPU:0'):
            x = tf.placeholder(tf.float32, [2, 2])
            product = tf.matmul(x, x, name='gpu_probe_matmul')
        with tf.Session(config=config) as sess:
            device = verify_session_device(sess, 'gpu:0')
            value = sess.run(product, {x: [[1, 2], [3, 4]]})
            np.testing.assert_array_equal(value, [[7, 10], [15, 22]])
            # 显式 GPU 放置且禁止 soft placement；成功执行即无法回退 CPU。
            placements = [product.device]
            assert placements[0].lower().endswith('gpu:0'), placements
            processes = subprocess.check_output([
                'nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
                '--format=csv,noheader'], text=True).splitlines()
            own = [line for line in processes if line.split(',')[0].strip() == str(os.getpid())]
            assert own and all(device['uuid'] in line for line in own), own
    return {'tensorflow': tensorflow.__version__, 'device': device,
            'matrix_result': value.tolist(), 'matmul_placements': placements,
            'probe_soft_placement': False,
            'process_gpu_mapping': own,
            'jfse_graphs': [check_graph(21), check_graph(80)],
            'model_forward_executed': False, 'optimizer_updates': 0,
            'synthetic_features_generated': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = run()
    content = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(content, encoding='utf-8')
    print(content)
