from tf_compat import tf
from runtime import session_config, verify_session_device
from train import CrossModal, ModelParams
config = session_config('gpu:0')
def main(_):
    graph = tf.Graph()
    model_params = ModelParams()
    model_params.update()

    with graph.as_default(), tf.device('/GPU:0'):
        model = CrossModal(model_params)
    with tf.Session(graph=graph,config=config) as sess:
        verify_session_device(sess, 'gpu:0')
        model.train(sess)


if __name__ == '__main__':
    tf.app.run()
