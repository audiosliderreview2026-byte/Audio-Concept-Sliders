"""Vector redraw of the original inversion diagram; only latent textures are raster."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.path import Path as MplPath
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
import os
FIG_OUT = Path(os.environ.get('THESIS_FIGURE_OUTPUT', ROOT / 'output')).resolve()
FIG_OUT.mkdir(parents=True, exist_ok=True)
OUT=FIG_OUT
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
                     'font.size':16,'pdf.fonttype':42})
fig=plt.figure(figsize=(12,8.05),facecolor='white')
ax=fig.add_axes([0,0,1,1]); ax.set(xlim=(0,12),ylim=(0,8.05)); ax.axis('off')
blue='#1468c3'; red='#dc6574'; purple='#675094'

def box(x,y,w,h,edge,fill,text=None,size=17,lw=1):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.15',
                     facecolor=fill,edgecolor=edge,lw=lw,zorder=2)
    ax.add_patch(p)
    if text: ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,zorder=4)
    return p

def arrow(a,b,color='black',lw=1.4,scale=14):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=scale,lw=lw,
                                color=color,zorder=4))

box(3.61,4.49,6.55,2.52,'#ec99a2','#fff5f5')
box(3.61,.65,6.55,2.43,'#8dc8ed','#f0f8ff')
box(4.62,7.12,4.52,.48,red,'#f8dfe2',r'$\mathbf{DDIM\ inversion}$ (source inversion)',18)
box(4.52,.08,4.75,.47,'#479adb','#d9edfb',r'$\mathbf{DDIM\ denoising}$ (reverse denoising)',18)

# Smooth harmonic texture, matching the schematic panels in the original PNG.
rng=np.random.default_rng(112)
t=np.linspace(0,1,256)[None,:]; f=np.linspace(0,1,256)[:,None]
clean=np.zeros((256,256))
for k in range(1,12):
    band=.067*k+.009*np.sin(8*t+0.45*k)+.006*np.sin(19*t)
    clean+=np.exp(-((f-band)/(.009+.001*k))**2)*np.exp(-.14*k)
clean*=.4+.6*np.exp(-((t-.48)/.35)**4)
clean+=.04*gaussian_filter(rng.normal(size=clean.shape),1.5)
clean=(clean-clean.mean())/clean.std()
noise=gaussian_filter(rng.normal(size=clean.shape),.55)
noise=(noise-noise.mean())/noise.std()
states=[np.sqrt(a)*clean+np.sqrt(1-a)*noise for a in [1,.72,.32,0]]
xs=[3.87,5.43,6.96,8.86]
for y,labels in [(5.31,[r'$z_0$',r'$z_1$',r'$z_2$',r'$z_T$']),
                 (1.46,[r'$\hat{z}_0$',r'$z_1$',r'$z_2$',r'$z_T$'])]:
    for x,state,label in zip(xs,states,labels):
        clip=box(x,y,1.09,1.13,'#d8deea','white',lw=.6)
        im=ax.imshow(state,extent=(x,x+1.09,y,y+1.13),origin='lower',aspect='auto',
                     cmap='viridis',vmin=-1.5,vmax=2.8,interpolation='bilinear',zorder=3)
        im.set_clip_path(clip)
        ax.text(x+.545,y+1.26,label,fontsize=24,ha='center',va='bottom',zorder=4)
    for i in range(2):
        a=(xs[i]+1.12,y+.565); b=(xs[i+1]-.06,y+.565)
        arrow(a,b) if y>4 else arrow(b,a)
    ax.text(8.47,y+.565,r'$\cdots$',ha='center',va='center',fontsize=27)
    if y<4: arrow((8.32,y+.565),(8.1,y+.565))

# Broad directional arrows below the latent panels.
def broad_arrow(x0,x1,y,color):
    d=1 if x1>x0 else -1
    ax.add_patch(Polygon([(x0,y-.05),(x1-d*.25,y-.05),(x1-d*.25,y-.15),
                         (x1,y),(x1-d*.25,y+.15),(x1-d*.25,y+.05),(x0,y+.05)],
                         closed=True,facecolor=color,edgecolor='none',zorder=3))
broad_arrow(4.04,9.77,5.0,'#dc7685')
broad_arrow(9.77,4.04,1.18,'#77b9eb')
ax.text(6.9,4.72,'increasing noise level (data '+r'$\rightarrow$'+' noise)',ha='center',fontsize=17)
ax.text(6.9,.9,'decreasing noise level (noise '+r'$\rightarrow$'+' data)',ha='center',fontsize=17)

# Input and output audio blocks with vector waveforms.
time=np.linspace(0,1,2100)
env=.12+.13*np.sin(8*time)**2+sum(.7*np.exp(-((time-o)/.045)**2) for o in [.15,.39,.65,.83])
wave=env*(.6*np.sin(2*np.pi*73*time)+.25*np.sin(2*np.pi*119*time)+.15*np.sin(2*np.pi*211*time))
wave/=np.max(np.abs(wave))
for y,text,col,edge,fill in [(5.0,'input\nwaveform $x$', '#0866b9','#9aaebf','#f5f7fa'),
                             (1.07,'reconstructed /\nedited\nwaveform $\\hat{x}$','#199326','#9bc79c','#f5fbf2')]:
    box(.11,y,1.93,1.82,edge,fill)
    ax.text(1.075,y+(1.22 if y<4 else 1.32),text,ha='center',va='center',fontsize=17 if y<4 else 18)
    ax.fill_between(.2+1.75*time,y+.48,y+.48+.29*wave,color=col,lw=0,zorder=4)

box(2.36,5.36,1.08,.9,purple,'#f0eaf7','VAE\nencoder',19)
arrow((2.05,5.81),(2.33,5.81));arrow((3.46,5.81),(3.82,5.81))
box(2.36,1.39,1.08,.98,purple,'#f0eaf7','VAE decoder\n+ vocoder',13)
arrow((3.82,1.88),(3.46,1.88));arrow((2.33,1.88),(2.05,1.88))

# Callout for the source-dependent terminal latent.
box(10.38,5.62,1.51,1.19,red,'#fff0f1',
    'instance-specific\nnoisy latent /\nsource-specific\ninitialization',13)
ax.add_patch(Polygon([(10.39,6.04),(9.94,5.79),(10.39,6.2)],closed=True,
                     facecolor='#fff0f1',edgecolor=red,lw=1,zorder=3))

# Route the noisy initialization through the frozen denoiser and back to z_T.
for vertices in [[(10.16,5.35),(10.85,5.35),(10.85,3.93),(8.76,3.93)],
                 [(8.76,3.62),(10.85,3.62),(10.85,2.02),(9.99,2.02)]]:
    path=MplPath(vertices,[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4])
    ax.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=15,
                               color=blue,lw=3,zorder=3))
box(5.11,3.31,3.64,.85,'#2995e5','#e2f2ff',lw=1.2)
ax.text(7.0,3.88,r'$\mathbf{Frozen\ denoising\ U\! -\! Net}$',ha='center',fontsize=18,zorder=4)
ax.text(7.0,3.53,'(text conditioning)',ha='center',fontsize=18,zorder=4)

OUT.mkdir(parents=True,exist_ok=True)
fig.savefig(OUT/'audioldm2_inversion.pdf',bbox_inches='tight',pad_inches=.025,dpi=450)
fig.savefig(OUT/'audioldm2_inversion.png',bbox_inches='tight',pad_inches=.025,dpi=220)
print(OUT/'audioldm2_inversion.pdf')
