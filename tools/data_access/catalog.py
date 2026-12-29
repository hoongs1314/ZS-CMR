"""模型只声明数据契约；学习型预处理仍由模型在本折训练集内拟合。"""
from tools.runtime.config import PROTOCOL

def dataset_shapes(protocol):
	"""返回当前协议下的全量行数、有效行数和标签列数"""
	return {
		'nuswide': (269648, 190421, 21), 'coco2017': (123287, 122218, 80),
		'mirflickr': (25000, 22483, 24) if protocol == "v1" else (25000, 21594, 18)
	}


DATASETS = dataset_shapes(PROTOCOL)
# 两个 MAT 导出入口只保存当前协议定义的样本集合
MAT_SUBSETS = ('train', 'query', 'gallery') if PROTOCOL == 'v1' else ('train', 'query', 'gallery', 'excluded')
MODELS = {
	'IDGH': ['raw'], 'DPBE': ['raw'], 'DDSPH': ['raw'], 'KDPH': ['raw'],
	'DePro': ['raw'], 'PuXIM': ['raw'], 'MSIH': ['heads'],
	'MDVAE': ['global'], 'JFSE': ['global', 'mat', 'semantics'],
	'ZSDH_ACC': ['global', 'mat', 'semantics'],
	'TZSHML': ['global', 'tzshml'],
}
ORDER = ['raw', 'heads', 'global', 'mat', 'semantics', 'tzshml']
