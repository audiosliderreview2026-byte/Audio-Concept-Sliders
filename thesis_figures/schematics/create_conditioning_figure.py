from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT = Path(__file__).resolve().parents[1]
import os
FIG_OUT = Path(os.environ.get('THESIS_FIGURE_OUTPUT', ROOT / 'output')).resolve()
FIG_OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':14,'pdf.fonttype':42})
fig=plt.figure(figsize=(12,5.0)); ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,12),ylim=(0,5));ax.axis('off')
blue='#285da1';green='#4e7b35'
def box(x,y,w,h,label,color=blue,fill='#dbe8fc',size=14):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025,rounding_size=.09',edgecolor=color,facecolor=fill,lw=1.2))
 ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size)
def arrow(a,b,label=None,color=blue):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,lw=1.5,color=color))
 if label: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.51,label,ha='center',va='bottom',fontsize=12,color=color)
box(.3,3.55,2.15,.9,'Text prompt\n“aggressive dog\nbarking”',green,'#e1efca')
box(3.05,3.55,1.7,.9,'Text encoder',green,'#e1efca')
box(5.35,3.55,2.1,.9,'Condition features $c$',green,'#e1efca')
arrow((2.48,4),(3.01,4),color=green);arrow((4.78,4),(5.31,4),color=green)
ax.add_patch(FancyBboxPatch((2.68,1.1),6.15,1.95,boxstyle='round,pad=.025,rounding_size=.12',edgecolor='#8e9baa',facecolor='#fafbfd',lw=1.1,zorder=0))
ax.text(4.35,2.79,'Denoising network',ha='center',fontsize=15)
box(.3,1.58,1.65,.85,'Noisy state $z_t$')
box(3.05,1.58,1.7,.85,'Audio features')
box(5.35,1.58,2.1,.85,'Cross-attention')
box(9.2,1.58,2.1,.85,'Predicted noise\n$\\epsilon_\\theta(z_t,t,c)$')
arrow((1.98,2),(3.01,2));arrow((4.78,2),(5.31,2),'Queries $Q$')
arrow((6.4,3.51),(6.4,2.47),'',green)
ax.text(6.57,3.21,'Keys $K$, values $V$',fontsize=12,color=green,ha='left')
arrow((7.48,2),(9.16,2),'Output layers')
box(3.05,.22,1.7,.55,'Timestep $t$',color='#8e9baa',fill='white',size=13)
arrow((3.9,.81),(3.9,1.54),color='#8e9baa')
ax.text(7.55,.55,'The sampler uses the predicted noise\nto calculate the next state.',ha='center',va='center',fontsize=13,color='#46515e')
fig.savefig(FIG_OUT/'text_conditioning.pdf',bbox_inches='tight',pad_inches=.04)
fig.savefig(FIG_OUT/'text_conditioning.png',bbox_inches='tight',pad_inches=.04,dpi=180)
