"""Recreate thesis diagrams and results; preserve non-programmatic assets explicitly.

Run --list first. This file itself uses only the Python standard library.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List every thesis figure and its provenance.')
    parser.add_argument('--check', action='store_true', help='Check frozen asset checksums and source availability; do not draw.')
    parser.add_argument('--group', nargs='+', choices=['schematics', 'heatmaps', 'results', 'assets', 'latex'],
                        default=['schematics', 'heatmaps'])
    parser.add_argument('--all', action='store_true', help='Run all groups, using the supplied plotting tables by default.')
    parser.add_argument('--experiment-repo', type=Path, help='Recompute results inputs from a local Audio-Concept-Sliders checkout instead of supplied plotting tables.')
    parser.add_argument('--output', type=Path, default=ROOT / 'output')
    parser.add_argument('--remeasure-audio', action='store_true', help='Revalidate/recompute acoustic features from WAVs instead of using released measured caches.')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    if args.list:
        for item in manifest:
            print(f"{item['chapter']} figure {item['figure_index']:2} | {item['status']:22} | "
                  f"{', '.join(item['assets']) or item['source']}")
        return
    if args.check:
        for item in manifest:
            for name in item['assets']:
                path = ROOT / 'assets/frozen' / Path(name).name
                if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError(f'Asset checksum mismatch: {path.name}')
            if item.get('source') and not (ROOT / item['source']).exists():
                raise FileNotFoundError(item['source'])
        info = json.loads((ROOT / 'data/plot_inputs_provenance.json').read_text(encoding='utf-8'))
        archive = ROOT / 'data/plot_inputs.json.gz'
        if hashlib.sha256(archive.read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('Plotting archive checksum mismatch')
        print(f'Checked {len(manifest)} figures: assets and sources present, checksums valid.')
        return
    groups = ['schematics', 'heatmaps', 'results', 'assets', 'latex'] if args.all else args.group
    repo = args.experiment_repo.resolve() if args.experiment_repo else None
    if args.remeasure_audio and repo is None:
        parser.error('--remeasure-audio requires --experiment-repo.')
    if 'results' in groups and repo is not None:
        required = ['scripts/repo_paths.py', 'evaluation/subjective/phase1_plausibility.ipynb',
                    'evaluation/subjective/phase2_emotion.ipynb', 'evaluation/subjective/phase3_preservation.ipynb',
                    'evaluation/subjective/features/phase2_audio_pk_features.json',
                    'evaluation/objective/study_experiment_results/tables/xp1_plausibility.csv']
        for name in required:
            if not (repo / name).is_file():
                parser.error(f'Missing experiment input: {repo / name}')
        if not any((repo / f'data/subjective/results_anonymized.sqlite{ext}').exists() for ext in ['', '.gz']):
            parser.error('Missing released anonymized response database; see README.')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(MPLBACKEND='Agg', MPLCONFIGDIR=str(out / '.matplotlib'),
               THESIS_FIGURE_OUTPUT=str(out), PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    commands = []

    def run(script):
        commands.append(str(script.relative_to(ROOT)))
        subprocess.run([sys.executable, str(script)], env=env, check=True, cwd=ROOT)

    # Copy first: numerical/diagram outputs below replace only what is actually regenerated.
    if 'assets' in groups:
        for item in manifest:
            for name in item['assets']:
                shutil.copy2(ROOT / 'assets/frozen' / Path(name).name, out / Path(name).name)
    if 'schematics' in groups:
        scripts = sorted({item['source'] for item in manifest if item['status'] == 'python_schematic'})
        for script in scripts:
            run(ROOT / script)
    if 'heatmaps' in groups:
        run(ROOT / 'plot_heatmaps.py')
    if 'results' in groups:
        results = out / 'results'
        env.update(THESIS_RESULTS_OUTPUT=str(results), THESIS_CACHED_FEATURES='0' if args.remeasure_audio else '1')
        if repo is not None:
            env['THESIS_EXPERIMENT_REPO'] = str(repo)
            scripts = ['collect_evidence.py', 'objective_evidence.py', 'make_figures.py', 'refine_figures.py', 'alignment_and_notes.py']
        else:
            env['THESIS_PLOT_INPUTS'] = str(ROOT / 'data/plot_inputs.json.gz')
            scripts = ['make_figures.py', 'refine_figures.py']
        for name in scripts:
            run(ROOT / 'analysis' / name)
        for path in (results / 'fig').glob('*.pdf'):
            shutil.copy2(path, out / path.name)
    if 'latex' in groups:
        target = out / 'latex'
        target.mkdir(exist_ok=True)
        for path in (ROOT / 'latex').glob('*.tex'):
            shutil.copy2(path, target / path.name)
    # Report what was drawn, what was copied, and what remains unavailable as numerical source.
    report = dict(groups=groups, scripts=commands, experiment_repo=str(repo) if repo else None,
                  cached_acoustic_features=not args.remeasure_audio,
                  figures=[dict(label=i['label'], status=i['status'], assets=i['assets'],
                                note=i.get('note')) for i in manifest],
                  python=sys.version)
    (out / 'reproduction_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Finished. Output: {out}')


if __name__ == '__main__':
    main()
