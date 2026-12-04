"""Analytical sampling density specified in Chapter 4; no experimental data."""
from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t

out = Path(os.environ.get('THESIS_FIGURE_OUTPUT', Path(__file__).resolve().parents[1] / 'output'))
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 18, 'pdf.fonttype': 42})
x = np.linspace(-20, 20, 1500)
fig, ax = plt.subplots(figsize=(9, 4.7), layout='constrained')
ax.plot(x, t.pdf(x / 3, df=5) / 3, color='#2f6da2', lw=2.5)
ax.set(xlabel=r'Slider coefficient $\alpha$', ylabel='Probability density', xlim=(-20, 20))
ax.axvline(0, color='#666666', lw=.8, ls='--')
ax.spines[['top', 'right']].set_visible(False)
for ext in ['pdf', 'png']:
    fig.savefig(out / ('slider_sampling_distribution.' + ext), dpi=220)
plt.close(fig)
