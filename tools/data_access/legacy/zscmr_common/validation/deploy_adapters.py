import hashlib
import json
import shutil
from pathlib import Path

stage = Path('/home/gmn/codes/dataset_extra/zscmr_common')
jfse = Path('/home/gmn/codes/ZS-CMR/Code_JFSE')
target = jfse / 'train.py'
source = target.read_bytes()
assert hashlib.sha256(source).hexdigest() == 'ccda917f58a959f6c86520eed927dd0814c8b20909688ab3707371ceabdf9cd2'
text = source.decode()
changes = {
	'[None, 200]': '[None, getattr(self.model_params, "num_classes", 200)]',
	"slim.fully_connected(net, 4096, scope='gi_fc_1')": "slim.fully_connected(net, self.model_params.visual_feats_dim, scope='gi_fc_1')",
	"slim.fully_connected(net, 300, scope='gt_fc_1')": "slim.fully_connected(net, self.model_params.word_vecs_dim, scope='gt_fc_1')",
	"slim.fully_connected(net, 300, scope='ri_fc_1')": "slim.fully_connected(net, self.model_params.attributes_dim, scope='ri_fc_1')",
	"slim.fully_connected(net, 300, scope='rt_fc_1')": "slim.fully_connected(net, self.model_params.attributes_dim, scope='rt_fc_1')"
}
for old, new in changes.items():
	assert text.count(old) == 1, old
	text = text.replace(old, new)
target.write_text(text)
for file, dest in [
	('jfse_gzsl.py', jfse / 'run_gzsl.py'), ('run_gzsl.m', Path('/home/gmn/codes/ZS-CMR/ZSDH_ACC/run_gzsl.m'))
]:
	assert not dest.exists()
	shutil.copyfile(stage / file, dest)
for name, revision, url in [
	('Code_JFSE', '3c9cac54bc5d9f184ffb64389883a7b9491aea05', 'https://github.com/CFM-MSG/Code_JFSE'),
	('ZSDH_ACC', '13b6d6c6df562226f422f82226d3b620670aae8e', 'https://github.com/Kailingyong/ZSDH_ACC')
]:
	(Path('/home/gmn/codes/ZS-CMR') / name / 'SOURCE.json').write_text(
		json.dumps(
			{
				'url': url, 'commit': revision,
				'local_upstream_history': r'E:\Master\文献阅读\阅读工作\临时处理\ZS-CMR-配置-20261106',
				'adaptation': 'fixed GZSL indices; CLIP global features and class-name semantics; see README_GZSL.md'
			}, indent = 2
			)
		)
print('Adapters installed; author losses and ZSDH solver unchanged')
