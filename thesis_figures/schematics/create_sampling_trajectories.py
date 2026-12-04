from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
ROOT = Path(__file__).resolve().parents[1]
import os
FIG_OUT = Path(os.environ.get('THESIS_FIGURE_OUTPUT', ROOT / 'output')).resolve()
FIG_OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':20,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(12,9.9))
fig.subplots_adjust(left=.075,right=.965,top=.79,bottom=.54,wspace=.26)
colors=['#b9504b','#2f6da2','#35816b']
titles=['(a) DDPM','(b) Deterministic DDIM','(c) Flow matching']
subtitles=['Stochastic reverse\ntransitions','Deterministic\ndenoising updates','Integration of a learned\nvelocity field']
for ax,col,title,sub in zip(axes,colors,titles,subtitles):
    ax.set(xlim=(-.06,1.08),ylim=(-.46,.65));ax.axis('off')
    ax.set_title(title,fontsize=23,fontweight='bold',pad=77)
    ax.text(.5,1.08,sub,ha='center',va='bottom',transform=ax.transAxes,fontsize=20,linespacing=1.15)
    ax.plot([0,1],[-.35,-.35],color='#d0d4d9',lw=.8)
    ax.annotate('',xy=(1,-.35),xytext=(0,-.35),arrowprops={'arrowstyle':'->','color':'#69717c','lw':1})
    ax.text(0,-.42,'Noise',ha='center',va='top',fontsize=19)
    ax.text(1,-.42,'Generated\noutput',ha='center',va='top',fontsize=19,linespacing=1.05)
    ax.text(.5,-.25,'Generation progress',ha='center',transform=ax.transAxes,fontsize=19)
    ax.scatter([0],[.12],s=92,facecolor='white',edgecolor=col,lw=1.6,zorder=6)
axes[0].annotate('',xy=(-.045,.57),xytext=(-.045,-.35),
                 arrowprops={'arrowstyle':'->','color':'#69717c','lw':1})
axes[0].text(-.20,.15,'Representation\ncoordinate',rotation=90,ha='center',va='center',fontsize=19)

# Repeated stochastic draws from the same initial state give different paths.
rng=np.random.default_rng(71)
for j,offset in enumerate([-.08,.08,.25]):
    x=np.linspace(0,1,24)
    jiggle=rng.normal(0,.065,len(x));jiggle[0]=0
    y=.12+.23*np.sin(np.pi*x)+offset*x+jiggle
    axes[0].plot(x,y,color=colors[0],lw=1.45,alpha=1 if j==1 else .38)
    axes[0].scatter([1],[y[-1]],s=45,color=colors[0],alpha=1 if j==1 else .38)
    if j==1:
        axes[0].scatter(x[1:-1],y[1:-1],s=9,color=colors[0])
        axes[0].annotate('new noise draws',xy=(x[10],y[10]),xytext=(.47,.58),
                         fontsize=18,ha='center',arrowprops={'arrowstyle':'->','color':colors[0],'lw':1})

# A deterministic DDIM sequence is schematic, not a measured curve.
x=np.linspace(0,1,200);y=.12+.27*np.sin(np.pi*x)-.02*x
axes[1].plot(x,y,color=colors[1],lw=2)
sel=np.linspace(0,199,9).astype(int)
axes[1].scatter(x[sel],y[sel],s=26,color=colors[1],zorder=5)
axes[1].annotate('successive states',xy=(x[sel[4]],y[sel[4]]),xytext=(.49,.58),
                 fontsize=18,ha='center',arrowprops={'arrowstyle':'->','color':colors[1],'lw':1})
axes[1].scatter([1],[y[-1]],s=45,color=colors[1])

# Curved ODE solution, contrasted with a straight conditional training path.
x=np.linspace(0,1,200);y=.12+.19*np.sin(np.pi*x)+.08*x
axes[2].plot([0,1],[.12,.2],ls=(0,(4,3)),color='#999999',lw=1.2)
axes[2].text(.52,-.065,'Example training\ninterpolation',ha='center',va='center',fontsize=17,color='#6d6d6d')
axes[2].plot(x,y,color=colors[2],lw=2)
for i in [25,70,115,160]:
    axes[2].add_patch(FancyArrowPatch((x[i],y[i]),(x[i+15],y[i+15]),
                       arrowstyle='-|>',mutation_scale=13,color=colors[2],lw=1.6,zorder=5))
axes[2].scatter([1],[y[-1]],s=45,color=colors[2])
axes[2].annotate('learned velocity',xy=(x[95],y[95]),xytext=(.5,.58),
                 fontsize=18,ha='center',arrowprops={'arrowstyle':'->','color':colors[2],'lw':1})

footers=[
    ('Predict noise '+r'$\epsilon_\theta$', 'Calculate reverse mean',r'$\mu_\theta$',
     'Draw next state', 'around this mean',r'$z_{t-1}=\mu_\theta+\sigma_t\xi_t$'),
    ('Predict noise '+r'$\epsilon_\theta$', 'Estimate clean state '+r'$\hat z_0$',
     'Recombine signal', 'and predicted noise',r'Weights fixed by $\bar\alpha_{t-1}$','No fresh noise'),
    ('Predict velocity '+r'$v_\theta$', 'Specify local rate of change',
     'Integrate using', 'a numerical solver', 'Example Euler update:',r'$u_{\tau+\Delta\tau}=u_\tau+\Delta\tau\,v_\theta$'),
]
for ax,col,lines in zip(axes,colors,footers):
    for i,line in enumerate(lines):
        ax.text(.5,-.48-.18*i,line,transform=ax.transAxes,ha='center',fontsize=21 if i==0 else 19,
                color=col if i==0 else '#252c34')
fig.text(.5,.12,'Vertical: one coordinate of the waveform, spectrogram, or latent state.',
         ha='center',fontsize=19,color='#5e6670')
fig.text(.5,.08,'Horizontal: progress through generation.',ha='center',fontsize=19,color='#5e6670')
fig.text(.5,.035,'Schematic paths: DDIM and flow-based sampling can both be deterministic and curved.',
         ha='center',fontsize=18,color='#5e6670')
out=FIG_OUT;out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'sampling_trajectories.pdf',bbox_inches='tight',pad_inches=.08)
fig.savefig(out/'sampling_trajectories.png',bbox_inches='tight',pad_inches=.08,dpi=200)
print('Saved sampling_trajectories.pdf and preview.')
