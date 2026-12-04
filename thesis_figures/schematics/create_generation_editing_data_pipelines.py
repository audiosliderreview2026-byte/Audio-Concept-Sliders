"""Original vector schematic: two DDIM routes for constructing pole examples."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
import os
FIG_OUT = Path(os.environ.get('THESIS_FIGURE_OUTPUT', ROOT / 'output')).resolve()
FIG_OUT.mkdir(parents=True, exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
    'font.size': 15, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
fig = plt.figure(figsize=(9.5, 10.0), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 9.5), ylim=(0, 10.0))
ax.axis('off')

ink = '#243246'
muted = '#536276'
line = '#596A80'
model_edge = '#71608F'
model_fill = '#F0ECF7'
source_edge = '#3B7697'
source_fill = '#E9F4FA'
negative_edge = '#367CB0'
negative_fill = '#E5F1FA'
positive_edge = '#BC6B36'
positive_fill = '#FFF0E2'

def box(cx, cy, width, height, label=None, edge=line, fill='white', size=15, weight='normal'):
    ax.add_patch(FancyBboxPatch(
        (cx-width/2, cy-height/2), width, height,
        boxstyle='round,pad=0.02,rounding_size=0.10',
        linewidth=1.35, edgecolor=edge, facecolor=fill, zorder=2))
    if label:
        ax.text(cx, cy, label, ha='center', va='center', color=ink,
                fontsize=size, fontweight=weight, linespacing=1.25, zorder=4)

def arrow(start, end, color=line, lw=1.5, style='-|>'):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,
                              mutation_scale=15,linewidth=lw,color=color,zorder=3))

def polyarrow(points, color=line):
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.5,zorder=3)
    arrow(points[-2],points[-1],color=color)

left, right = 2.40, 7.10
ax.text(4.75,9.70,'Constructing examples at two semantic poles',
        ha='center',va='center',fontsize=19,fontweight='bold',color=ink)
ax.text(4.75,9.30,r'The same pole descriptions $c_{-}$ and $c_{+}$ in both routes',
        ha='center',va='center',fontsize=14,color=muted)

# Subtle backgrounds keep the routes visually separate without extra boxes.
for x in [.20,4.90]:
    ax.add_patch(FancyBboxPatch((x,.46),4.40,8.35,
        boxstyle='round,pad=.015,rounding_size=.14',
        facecolor='#FAFBFD',edgecolor='#D9E0E8',linewidth=1,zorder=0))
ax.text(left,8.48,'A. Direct generation',ha='center',va='center',
        fontsize=18,fontweight='bold',color=ink)
ax.text(right,8.48,'B. Editing real recordings',ha='center',va='center',
        fontsize=18,fontweight='bold',color=ink)

box(left,7.55,3.35,1.20,edge='#7A8797',fill='#F0F3F7')
ax.text(left,7.90,'Sample fresh noise',ha='center',va='center',fontsize=16,color=ink)
ax.text(left,7.28,r'$z_T^{(j)}\sim\mathcal{N}(0,I)$',ha='center',va='center',fontsize=19,color=ink)

# Separate the general collection, retrieval mechanism, and retrieved dataset.
box(right,7.70,3.90,.95,'Large, general-purpose\nunlabeled audio datasets',
    edge=source_edge,fill=source_fill,size=15)
arrow((right,7.20),(right,6.86))
box(right,6.43,3.90,.80,'Text–audio retrieval model',
    edge=model_edge,fill=model_fill,size=15)
arrow((right,6.01),(right,5.65))
box(right,5.15,3.90,.95,edge=source_edge,fill=source_fill)
ax.text(right,5.33,'Target-event dataset\n(no fine-grained labels)',
        ha='center',va='center',fontsize=14.5,color=ink,linespacing=1.25)
# Three schematic waveforms suggest different source performances, not data.
for j, cx in enumerate([6.14,7.10,8.06]):
    x=np.linspace(-.31,.31,140)
    centers=[[-.20,.02,.21],[-.19,-.08,.16],[-.15,.15]][j]
    wave=sum(np.exp(-((x-c)/.045)**2)*np.sin((65+9*j)*x) for c in centers)
    ax.plot(cx+x,4.90+.075*wave,color=source_edge,lw=1.1,zorder=4)

arrow((right,4.65),(right,4.38))
box(right,3.99,3.35,.73,'DDIM inversion',edge=model_edge,fill=model_fill,size=16)
arrow((right,3.60),(right,3.04))
ax.text(right,3.30,r'Source-dependent noise $z_T(x_i)$',ha='center',va='center',
        fontsize=14,color=muted,
        bbox=dict(facecolor='#FAFBFD',edgecolor='none',pad=5),zorder=5)

# Left path goes directly from fresh noise to denoising.
arrow((left,6.93),(left,3.04))

for cx in [left,right]:
    box(cx,2.55,3.35,.94,
        'DDIM denoising\n'+r'conditioned on $c_{-}$ or $c_{+}$',
        edge=model_edge,fill=model_fill,size=15)
    neg, pos = cx-.96,cx+.96
    polyarrow([(cx,2.06),(cx,1.59),(neg,1.59),(neg,1.35)])
    polyarrow([(cx,2.06),(cx,1.59),(pos,1.59),(pos,1.35)])
    box(neg,.98,1.70,.69,'Negative-pole\nexamples',edge=negative_edge,fill=negative_fill,size=14)
    box(pos,.98,1.70,.69,'Positive-pole\nexamples',edge=positive_edge,fill=positive_fill,size=14)

ax.text(left,.25,'Repeat across seeds',ha='center',va='center',fontsize=14,color=muted)
ax.text(right,.25,'Repeat across source recordings',ha='center',va='center',fontsize=14,color=muted)

out=FIG_OUT;out.mkdir(parents=True,exist_ok=True)
pdf=out/'generation_editing_data_pipelines.pdf'
png=out/'generation_editing_data_pipelines.png'
fig.savefig(pdf,bbox_inches='tight',pad_inches=.055)
fig.savefig(png,bbox_inches='tight',pad_inches=.055,dpi=240)
print(pdf)
print(png)
