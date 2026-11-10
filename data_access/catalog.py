"""模型只声明数据契约；学习型预处理仍由模型在本折训练集内拟合。"""
DATASETS = {'nuswide': (269648, 190421, 21), 'coco2017': (123287, 122218, 80),
            'mirflickr': (25000, 22483, 24)}
MODELS = {
    'IDGH': ['raw'], 'DPBE': ['raw'], 'DDSPH': ['raw'], 'KDPH': ['raw'],
    'DePro': ['raw'], 'PuXIM': ['raw'], 'MSIH': ['heads'],
    'MDVAE': ['global'], 'JFSE': ['global', 'mat', 'semantics'],
    'ZSDH_ACC': ['global', 'mat', 'semantics'],
    'TZSHML': ['global', 'tzshml'],
    'CLIP-cosine': ['global'], 'CLIP-RH': ['global'], 'CLIP-PCA-ITQ': ['global'],
}
ORDER = ['raw', 'heads', 'global', 'mat', 'semantics', 'tzshml']
