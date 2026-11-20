import shutil
import subprocess
from pathlib import Path

home = Path('/home/gmn')
extra = home / 'codes/dataset_extra'
common = extra / 'zscmr_common'
root = home / 'codes/ZS-CMR'
for src, dst in [
	('dataset_extra_README.md', extra / 'README.md'), ('common_README.md', common / 'README.md'),
	('JFSE_README_GZSL.md', root / 'Code_JFSE/README_GZSL.md'),
	('ZSDH_README_GZSL.md', root / 'ZSDH_ACC/README_GZSL.md'),
	('MSIH_SETUP.md', root / 'MSIH/SETUP_COMPARISON_20261106.md')
]:
	assert not dst.exists(), str(dst)
	shutil.move(str(common / src), str(dst))
for name in ['Code_JFSE', 'ZSDH_ACC']:
	p = root / name / 'README.md'
	if p.exists():
		text = p.read_text()
		p.write_text('[本项目 COCO/NUS-WIDE 固定三折配置与运行说明](README_GZSL.md)\n\n' + text)
	else:
		p.write_text('# ' + name + '\n\n[COCO/NUS-WIDE 固定三折配置与运行说明](README_GZSL.md)\n')
p = root / 'MSIH/README.md'
p.write_text(
	p.read_text().replace(
		'# MSIH\n', '# MSIH\n\n[2026-11-06 对比准备：隔离环境、GPU 0 授权与实际验证](SETUP_COMPARISON_20261106.md)\n', 1
		)
	)
p = root / 'README.md'
text = p.read_text()
anchor = '## 使用方式'
addition = '## 本次统一数据对比准备\n\n- 公共数据处理与目录用途见 [dataset_extra/README.md](../dataset_extra/README.md)。\n- [JFSE](Code_JFSE/README_GZSL.md)：`jfse_tf115`，CPU TensorFlow 1.15；固定三折、多标签输入与共享随机超平面哈希适配。\n- [ZSDH-ACC](ZSDH_ACC/README_GZSL.md)：`zsdh_octave`，Octave 9.4；保留作者离散求解器。\n- [MSIH](MSIH/SETUP_COMPARISON_20261106.md)：既有 GZSL 适配，使用隔离的 `zscmr_torch221`；本轮 GPU 0 小批次验证。\n\n三种方法均接入现有 COCO2017/NUS-WIDE 三折；本次只完成数据、环境与小规模验证，未启动完整实验。\n\n'
assert anchor in text
p.write_text(text.replace(anchor, addition + anchor, 1))
validation = common / 'validation'
validation.mkdir(exist_ok = False)
for name in [
	'deploy_adapters.py', 'validate_all.py', 'msih_smoke.py', 'semantic_and_smoke.py', 'jfse_gzsl.py', 'run_gzsl.m'
]:
	shutil.move(str(common / name), str(validation / name))
sources = common / '_sources'
sources.mkdir(exist_ok = False)
shutil.move(str(extra / 'zsdh_source.tar.gz'), str(sources / 'ZSDH_ACC_13b6d6c.tar.gz'))
for env, directory, explicit, pip in [
	('jfse_tf115', root / 'Code_JFSE', 'environment.explicit.txt', 'requirements.lock.txt'),
	('zsdh_octave', root / 'ZSDH_ACC', 'environment.explicit.txt', None),
	('zscmr_torch221', root / 'MSIH', 'environment.comparison.explicit.txt', 'requirements.comparison.lock.txt')
]:
	result = subprocess.run(
		[str(home / 'miniconda3/bin/conda'), 'list', '-n', env, '--explicit'], capture_output = True, text = True,
		check = True
		)
	(directory / explicit).write_text(result.stdout)
	if pip:
		result = subprocess.run(
			[str(home / 'miniconda3/envs' / env / 'bin/python'), '-m', 'pip', 'freeze'], capture_output = True, text = True,
			check = True
			)
		(directory / pip).write_text(result.stdout)
print('README files and exact environment snapshots written')
