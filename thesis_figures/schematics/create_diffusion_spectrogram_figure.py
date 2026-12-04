from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
import os
FIG_OUT = Path(os.environ.get('THESIS_FIGURE_OUTPUT', ROOT / 'output')).resolve()
FIG_OUT.mkdir(parents=True, exist_ok=True)
OUT = FIG_OUT
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 15,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
rng = np.random.default_rng(312)
fs = 16000
duration = 1.6
time = np.arange(int(fs*duration))/fs
wave = np.zeros_like(time)
# A reproducible synthetic impact sequence, solely for the spectrogram illustration.
for onset in [.12, .55, .99, 1.37]:
    rel = time-onset
    active = rel >= 0
    tt = np.maximum(rel, 0)
    burst = rng.normal(size=time.size)*np.exp(-tt/.012)
    resonances = sum(
        a*np.sin(2*np.pi*f*tt+phase)*np.exp(-tt/decay)
        for f,a,decay,phase in [
            (210,.9,.17,.1),(460,.65,.13,.6),(870,.45,.09,.3),
            (1410,.29,.065,.8),(2350,.17,.045,.4)
        ]
    )
    wave += active*(.32*burst+resonances)
nfft, hop = 512, 96
frames = np.lib.stride_tricks.sliding_window_view(wave,nfft)[::hop]
spectrum = np.abs(np.fft.rfft(frames*np.hanning(nfft),axis=1)).T[:130]
spec = np.log1p(100*spectrum/(spectrum.max()+1e-12))
# Normalize the representation before the additive Gaussian corruption.
spec = (spec-spec.mean())/(spec.std()+1e-12)
states = [spec]
alpha = [1., .72, .35, .075, .0001]
for before, after in zip(alpha[:-1], alpha[1:]):
    retain = after/before
    states.append(np.sqrt(retain)*states[-1]+np.sqrt(1-retain)*rng.normal(size=spec.shape))

fig = plt.figure(figsize=(10.8,7.1),facecolor="white")
ax = fig.add_axes([0,0,1,1])
ax.set_xlim(0,1)
ax.set_ylim(0,1)
ax.axis("off")
blue, green, ink = "#244e87", "#3c6a32", "#151b24"
centers = [.13,.315,.5,.685,.87]
# The matrix strip is spectrogram-shaped; it is not a decoded diffusion trajectory.
for x, field in zip(centers,states):
    panel = fig.add_axes([x-.082,.442,.164,.245])
    panel.imshow(field,origin="lower",aspect="auto",cmap="magma",
                 interpolation="nearest",vmin=-1.5,vmax=3.)
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_edgecolor("#8e8e8e")
        spine.set_linewidth(.65)

def label(x,y,s,size=17,color=ink,**kw):
    ax.text(x,y,s,ha="center",va="center",fontsize=size,color=color,**kw)

def state(x,y,s,color):
    ax.add_patch(Ellipse((x,y),.069,.105,facecolor="white",
                        edgecolor=color,linewidth=1.65))
    label(x,y,s,22)

def connect(x1,x2,y,color):
    ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle="-|>",
                 mutation_scale=20,linewidth=1.8,color=color))

for x,s in [(.13,r"$z_0$"),(.5,r"$z_t$"),(.87,r"$z_T$")]:
    state(x,.833,s,blue)
connect(.17,.46,.833,blue)
connect(.54,.83,.833,blue)
label(.5,.741,"Forward process: fixed Gaussian corruption",18,blue)

label(.5,.378,"Reverse process: generation from noise",18,green)
for x,s in [(.13,r"$\widehat{z}_0$"),(.5,r"$z_t$"),(.87,r"$z_T$")]:
    state(x,.283,s,green)
connect(.83,.54,.283,green)
connect(.46,.17,.283,green)
label(.016,.565,"Audio representation",14,rotation=90)
label(.986,.565,"Noise space",14,rotation=-90)

crop = Bbox.from_extents(0,1.5,10.8,7.1-50/72)
fig.savefig(OUT/"diffusion_process.pdf",facecolor="white",bbox_inches=crop,metadata={
    "Title":"Forward diffusion and reverse generation",
    "Author":"Thesis illustration",
    "Subject":"Illustrative forward corruption and reverse generation of audio representations"
})
fig.savefig(OUT/"diffusion_process.png",dpi=180,facecolor="white",bbox_inches=crop)
plt.close(fig)
print("Saved spectrogram diffusion PDF and PNG.")
