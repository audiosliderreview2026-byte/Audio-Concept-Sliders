"""Rebuild the published PDF figures from anonymized ratings and metric tables."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
for name in ['collect_evidence.py','objective_evidence.py','make_figures.py','refine_figures.py','alignment_and_notes.py']:
    subprocess.run([sys.executable,str(root/'evaluation/figures/scripts'/name)],check=True,cwd=root)
