"""Record provenance and create an Overleaf bundle with no participant records."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,platform,shutil,zipfile
import importlib.metadata as metadata
root=Path.cwd();out=root/'thesis_results';base=Path.home()/'AudioLDM2/audioldm2_slider_project/evaluation'
inputs=[root/'results_snapshot.sqlite',*[root/f'phase{i}_analysis.ipynb' for i in [1,2,3]],root/'phase2_audio_if_features.json',root/'phase2_audio_pk_features.json',root/'phase2_audio_if_review.csv',root/'phase2_audio_if_rereview.csv',root/'phase2_intensity_frequency.py',base/'XP123_objective_metrics.ipynb',*[base/'study_experiment_results/tables'/f for f in ['xp1_plausibility.csv','xp2_slider_effect.csv','xp3_identity_preservation_provisional.csv','study_metrics_for_perceptual_correlations.csv']]]
def record(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return dict(path=str(path),bytes=path.stat().st_size,modified_at_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),sha256=h.hexdigest())
manifest=dict(prepared='2026-11-23',python=platform.python_version(),software={name:metadata.version(name) for name in ['numpy','pandas','scipy','matplotlib','seaborn','nbformat']},inputs=[record(path) for path in inputs if path.exists()],primary_model_grid='Turchet_baseline_pk_rebuilt_v2',rendering='Vector PDF text/lines, rasterized dense point clouds')
(out/'tables/source_manifest.json').write_text(json.dumps(manifest,indent=2))
bundle=out/'overleaf_results';shutil.rmtree(bundle);bundle.mkdir();(bundle/'fig').mkdir()
for name in ['results_draft.tex','presentation_audit.tex','README.txt']:shutil.copy2(out/name,bundle/name)
shutil.copy2(out/'preview.tex',bundle/'main.tex')
for path in (out/'fig').glob('*.pdf'):shutil.copy2(path,bundle/'fig'/path.name)
with zipfile.ZipFile(out/'overleaf_results.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
 for path in sorted(bundle.rglob('*')):
  if path.is_file():archive.write(path,path.relative_to(bundle))
print('Packaged',len(list((bundle/'fig').glob('*.pdf'))),'PDF figures; no raw data or participant records.')
