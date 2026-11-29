"""Lightweight checks: syntax, cleared notebooks, dataset checksum metadata."""
from pathlib import Path
import ast,json
ROOT=Path(__file__).resolve().parents[1]
python_files=notebooks=0
for path in ROOT.rglob('*'):
 if '.git' in path.parts or '.venv' in path.parts or not path.is_file():continue
 if path.suffix=='.py':ast.parse(path.read_text());python_files+=1
 if path.suffix=='.ipynb':
  notebook=json.loads(path.read_text())
  assert all(not c.get('outputs') and c.get('execution_count') is None for c in notebook['cells'] if c['cell_type']=='code'),path
  notebooks+=1
manifest=json.loads((ROOT/'data/assets.json').read_text())
for group,assets in manifest['groups'].items():
 for asset in assets:
  assert len(asset['sha256'])==64 and asset['bytes']<2*1024**3
print(f'OK: {python_files} Python files, {notebooks} cleared notebooks, {sum(map(len,manifest["groups"].values()))} asset archives.')
