"""只读静态准备检查；退出码 2 表示核心方法尚不具备训练条件。"""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parent
count = 0
for path in root.rglob('*.py'):
	if '.git' in path.parts:
		continue
	ast.parse(path.read_text(encoding = 'utf-8-sig'), filename = str(path))
	count += 1
source = json.loads((root / 'SOURCE.json').read_text(encoding = 'utf-8'))
print(
	json.dumps(
		{
			'python_files_parsed': count, 'source': source,
			'remaining_blockers': 'See ADAPTATION.md; model mechanism incomplete',
			'training_started': False
		}, ensure_ascii = False, indent = 2
		)
	)
raise SystemExit(2)
