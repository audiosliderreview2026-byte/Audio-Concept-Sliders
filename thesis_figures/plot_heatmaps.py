"""Recreate the displayed adjective heatmaps, WITHOUT inventing numerical scores.

The JSON files contain RGB fills extracted from the submitted PDF, not CLAP
measurements. Statistical reanalysis requires the original similarity matrices.
"""
from pathlib import Path
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
out = Path(os.environ.get('THESIS_FIGURE_OUTPUT', ROOT / 'output'))
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 18, 'pdf.fonttype': 42})
words = ['soft', 'gentle', 'steady', 'mellow', 'soothing', 'relaxed', 'calm', 'tranquil', 'pleasant',
         'easygoing', 'violent', 'angry', 'ferocious', 'aggressive', 'crazed', 'maniacal', 'explosive',
         'panicky', 'shrill', 'rushed']
for mode in ['editing', 'generation']:
    stem = 'Median_21_' + mode
    data = json.loads((ROOT / 'data' / (stem + '_colours.json')).read_text())
    colours = np.array(data['cells']).reshape(4, 21, 3)
    editing = mode == 'editing'
    fig = plt.figure(figsize=(14, 8.4 if editing else 7.6), facecolor='white')
    ax = fig.add_axes([.235, .36, .64, .49] if editing else [.235, .32, .615, .53])
    for r in range(4):
        for c in range(21):
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=colours[r, c], edgecolor='none'))
    ax.set(xlim=(0, 21), ylim=(4, 0), ylabel='Text prompt group')
    ax.set_xticks(np.arange(21) + .5, words + ['ORIGINAL' if editing else 'NEUTRAL'],
                  rotation=65, ha='right', rotation_mode='anchor')
    ax.set_yticks(np.arange(4) + .5, ['CALM prompts\n(median)', 'ANGRY prompts\n(median)',
                                    'text: "footsteps"', 'ANGRY − CALM'])
    ax.tick_params(pad=8, length=4)
    ax.set_ylabel('Text prompt group', fontsize=19, labelpad=20)
    if not editing:
        ax.set_xlabel('Generated audio', fontsize=19, labelpad=16)
    title = ('Median calm/angry text–audio CLAP similarity\nacross 236 source sounds' if editing else
             'Calm/angry CLAP similarity\nacross 160 matched generation seeds')
    ax.set_title(title, fontsize=21, pad=20, linespacing=1.3)
    for x, style in [(10, '-'), (20, '--')]:
        ax.axvline(x, color='#1f77b4', lw=2, ls=style)
    for y in [2, 3]:
        ax.axhline(y, color='#1f77b4', lw=2, ls='--')
    cax = fig.add_axes([.9, .36, .017, .49] if editing else [.875, .32, .017, .53])
    bar = data['bar']
    for r, rgb in enumerate(bar):
        cax.add_patch(Rectangle((0, 1-(r+1)/len(bar)), 1, 1/len(bar), facecolor=rgb, edgecolor='none'))
    cax.set(xlim=(0, 1), ylim=(0, 1), xticks=[])
    if editing:
        ticks = (np.array([59.735177, 116.197801, 172.660426, 229.123050, 285.585674])-39.6)/277.2
        labels = ['0.00', '0.05', '0.10', '0.15', '0.20']
    else:
        ticks = (np.array([126.965314, 168.124999, 209.284684, 250.444370, 291.604055, 332.763740])-113.76)/219.6
        labels = ['−0.05', '0.00', '0.05', '0.10', '0.15', '0.20']
    cax.set_yticks(ticks, labels, fontsize=17)
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position('right')
    cax.set_ylabel('CLAP similarity / signed pole difference', fontsize=18, labelpad=14)
    cax.tick_params(pad=6)
    for ext in ['pdf', 'png']:
        fig.savefig(out / (stem + '.' + ext), dpi=180)
    plt.close(fig)
    print('Saved display-only reproduction:', stem)
