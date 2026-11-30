"""Launch objective-evaluation tools with the repository's import paths configured.

Examples (run from the repository root):
    python scripts/run_evaluation.py --list
    python scripts/run_evaluation.py fit-gmm --help
    python scripts/run_evaluation.py --dry-run render-edits --input_dir data/example

Arguments after TOOL are passed unchanged. Models are never loaded by this launcher.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {
    'fit-gmm': ('evaluation/objective/fit_gmm_clap_pca_score.py', 'Fit CLAP/PCA/GMM on reference audio, then score audio'),
    'score-gmm': ('evaluation/objective/score_structured_gmm_dataset.py', 'Score the structured study audio with a fitted PCA/GMM'),
    'score-existing-gmm': ('evaluation/objective/eval_existing_edits_gmm_likelihood.py', 'Score legacy existing-edit folders and reference audio'),
    'render-edits': ('training/audioldm2_slider/generate_slider_evaluation_updated.py', 'Render Student-t alpha edits with DDIM inversion'),
    'render-baselines': ('evaluation/objective/inference/batch_render_lora_slider_student_t.py', 'Render alpha edits plus prompt-only baselines'),
    'reverse-edits': ('training/audioldm2_slider/reverse_slider_edits.py', 'Plan/render/CLAP-score the study forward/reverse comparison'),
    'clap-render-and-score': ('evaluation/objective/eval_lora_slider_clap.py', 'Historical combined renderer and adjective CLAP evaluator'),
    'identity-perturbation': ('evaluation/objective/eval_slider_identity_loop_optimized.py', 'Historical perturbation-removal loop with spectral cosine'),
    'identity-reconstruction': ('evaluation/objective/eval_inversion_identity_baseline.py', 'Inversion-only reconstruction baseline'),
    'figures': ('scripts/reproduce_figures.py', 'Rebuild thesis PDFs from saved subjective/objective evidence'),
}


def command(tool, arguments):
    path = ROOT / TOOLS[tool][0]
    if not path.is_file():
        raise FileNotFoundError(path)
    return [sys.executable, str(path), *arguments]


def environment():
    env = os.environ.copy()
    paths = [ROOT/'training', ROOT/'evaluation/objective', ROOT/'vendor/AudioLDM2', ROOT]
    existing = env.get('PYTHONPATH')
    env['PYTHONPATH'] = os.pathsep.join([str(p) for p in paths] + ([existing] if existing else []))
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', action='store_true', help='List entry points without importing numerical/GPU packages')
    parser.add_argument('--dry-run', action='store_true', help='Print the command instead of running it; put before TOOL')
    parser.add_argument('tool', nargs='?', choices=TOOLS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.list:
        for name, (path, description) in TOOLS.items():
            print(f'{name:24s} {description}\n{"":24s} {path}')
        return 0
    if args.tool is None:
        parser.error('Choose TOOL, or use --list')
    forwarded = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    cmd = command(args.tool, forwarded)
    if args.dry_run:
        print('Working directory:', ROOT)
        print('PYTHONPATH:', environment()['PYTHONPATH'])
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, cwd=ROOT, env=environment()).returncode


if __name__ == '__main__':
    raise SystemExit(main())
