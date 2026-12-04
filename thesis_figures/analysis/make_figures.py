"""Chapter-specific Seaborn figures, based on the four results notebooks.
Read-only inputs; figures use supported quantile summaries plus descriptive
GCV cubic smoothing splines, not interpolating curves or significance tests.
"""

from pathlib import Path as _RepositoryPath
import os as _os, sys as _sys
_SCRIPT_DIR = _RepositoryPath(__file__).resolve().parent
_REPO = _RepositoryPath(_os.environ.get('THESIS_EXPERIMENT_REPO', _SCRIPT_DIR.parent)).resolve()
_OUT = _RepositoryPath(_os.environ['THESIS_RESULTS_OUTPUT']).resolve()
_WORK = _OUT / '.work'
_WORK.mkdir(parents=True, exist_ok=True)
_sys.path[:0] = [str(_REPO / 'app'), str(_REPO / 'evaluation/subjective'), str(_REPO / 'evaluation/objective')]
_os.chdir(_SCRIPT_DIR if _os.environ.get('THESIS_PLOT_INPUTS') else _REPO / 'app')
for _p in [_OUT / 'tables', _OUT / 'fig']: _p.mkdir(parents=True, exist_ok=True)


from pathlib import Path
import pickle,json,re,ast
import nbformat
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import make_smoothing_spline
ROOT=Path.cwd();OUT=_OUT;FIG=OUT/'fig'
from plot_inputs import load_inputs
p = load_inputs()['p'] if _os.environ.get('THESIS_PLOT_INPUTS') else pickle.load(open(str(_WORK / 'subjective_evidence.pkl'),'rb'))
o = load_inputs()['o'] if _os.environ.get('THESIS_PLOT_INPUTS') else pickle.load(open(str(_WORK / 'objective_evidence.pkl'),'rb'))
sns.set_theme(style='whitegrid',context='paper',font_scale=1.3)
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200,'axes.facecolor':'white','grid.color':'#DDE2E8','grid.linewidth':.65,'axes.labelcolor':'#14202D','text.color':'#14202D','axes.titleweight':'semibold'})
families=['plugin','plugin_turchet_center','youtube','youtube+residual']
names=['Plugin','Plugin grid centers','YouTube separated','YouTube + residual']
colors=dict(zip(names,['#0072B2','#C026A0','#009E73','#E66100']))
colors.update({'YouTube with residual':colors['YouTube + residual'],'Turchet':'#7040C6','Plugin original':'#142C48','YouTube original':'#D62728'})
labels=dict(zip(families,names)); audit=[]
DISPLAY_NAMES = {
 'Plugin grid centers':'Walker2 shared', 'Plugin originals':'Walker2 originals',
 'Plugin original':'Walker2 original', 'Plugin':'Walker2 diverse',
 'YouTube with residual':'Youtube with background', 'YouTube + residual':'Youtube with background',
 'YouTube separated':'Youtube isolated', 'YouTube originals':'Youtube originals',
 'YouTube original':'Youtube original'}
def display_name(value):
 for old,new in sorted(DISPLAY_NAMES.items(),key=lambda x:-len(x[0])):value=value.replace(old,new)
 return value

def save(fig,name):
 from matplotlib.text import Text
 for artist in fig.findobj(Text):artist.set_text(display_name(artist.get_text()))
 fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
 fig.savefig(FIG/(name+'.png'),bbox_inches='tight')
 plt.close(fig)
 print('Saved',name,flush=True)
def alpha_summary(g,y,label,objective=False):
 g=g.dropna(subset=['alpha',y]).copy()
 if len(g)<20 or g.alpha.nunique()<3:return pd.DataFrame()
 maximum=min(24 if objective else 10,max(1,len(g)//25),g.alpha.nunique())
 chosen=None
 for q in range(maximum,0,-1):
  bins=pd.qcut(g.alpha,q=q,duplicates='drop'); h=g.assign(bin=bins)
  count=h.groupby('bin',observed=True).size()
  if objective:
   support=h.groupby('bin',observed=True).original_relative_path.nunique()
   required=min(g.original_relative_path.nunique(),max(3,int(np.ceil(g.original_relative_path.nunique()*.5))))
   okay=count.ge(25).all() and support.ge(required).all() and count.max() <= 1.5*count.min()
  else:
   support=h.groupby('bin',observed=True).participant.nunique()
   okay=count.ge(20).all() and support.ge(min(5,g.participant.nunique())).all() and count.max() <= 1.5*count.min()
  if okay or q==1:chosen=h;break
 rows=[]
 for key,b in chosen.groupby('bin',observed=True):
  if objective:
   units=b.groupby('original_relative_path')[['alpha',y]].median()
   value=units[y].median(); x=units.alpha.median()
  else:
   units=b.groupby('participant')[['alpha',y]].mean()
   value=units[y].mean(); x=b.alpha.median()
  rng=np.random.default_rng(42)
  draws=rng.choice(units[y].to_numpy(),size=(1000,len(units)),replace=True)
  boot=np.median(draws,axis=1) if objective else np.mean(draws,axis=1)
  low,high=np.quantile(boot,[.025,.975])
  rows.append(dict(alpha=x,value=value,ci_low=low,ci_high=high,n=len(b),units=len(units),lower=b.alpha.min(),upper=b.alpha.max()))
 result=pd.DataFrame(rows).sort_values('alpha').drop_duplicates('alpha')
 for row in result.to_dict('records'):audit.append(dict(figure=label,metric=y,unit='source' if objective else 'participant',**row))
 return result

def smooth(ax,g,y,color,label,objective=False,scatter=False):
 h=g.loc[g.alpha.between(-20,20)].dropna(subset=['alpha',y])
 if scatter:sns.scatterplot(data=h,x='alpha',y=y,color=color,s=7,alpha=.32,linewidth=0,legend=False,ax=ax,rasterized=True)
 t=alpha_summary(h,y,label,objective)
 if t.empty:return
 ax.plot(t.alpha,t.value,'o',ms=4,color=color,alpha=1)
 ax.fill_between(t.alpha,t.ci_low,t.ci_high,color=color,alpha=.14,linewidth=0)
 ax.plot(t.alpha,t.value,color=color,label=label,lw=2.3)
 ax.set_xlim(-15,15)

def legend_families(fig,items=names,y=None,ncol=2):
 handles=[Line2D([],[],color=colors[n],lw=2.5,ls=('--' if n=='Plugin original' else ':' if n=='YouTube original' else '-'),label=n) for n in items]
 if any(line.get_label()=='Pooled linear regression' for ax in fig.axes for line in ax.lines):handles.append(Line2D([],[],color='#151515',lw=2.3,ls='--',label='Pooled linear regression'))
 fig.legend(handles=handles,loc='outside lower center',ncol=min(ncol,2),frameon=False,fontsize=10)

# 1. XP1 full 10 s recordings: same inputs and baseline definitions as objective notebook.
f,axs=plt.subplots(2,2,figsize=(10,7.4),sharex=True,sharey=True,layout='constrained')
for ax,fam in zip(axs.flat,families):
 g=o['xp1'].loc[o['xp1'].file_role.eq('edit') & o['xp1'].stimulus_family.eq(fam)]
 smooth(ax,g,'log_likelihood',colors[labels[fam]],labels[fam],True,True)
 for baseline,style,col in zip(o['baselines'],['--','-.',':'],['#142C48','#D62728','#7040C6']):
  ax.axhline(baseline['median'],ls=style,color=col,lw=1,label=baseline['name'])
 ax.set_title(labels[fam],loc='left');ax.set(xlabel='',ylabel='')
ax=axs[0,0]; handles,labs=ax.get_legend_handles_labels()
f.legend(handles[-3:],labs[-3:],loc='outside lower center',ncol=1,frameon=False,fontsize=10)
[ax.set_xlabel('Signed edit coefficient α') for ax in axs[-1,:]];f.supylabel('GMM log likelihood')
save(f,'plausibility_objective')

# 2. Phase 1: no Turchet-rated originals occur in this snapshot.
m=p['phase1']['main'];f,axs=plt.subplots(2,1,figsize=(7.8,8.4),layout='constrained')
for ax,y,title in zip(axs,['plausibilite','integrite'],['Naturalness','Recording artefacts']):
 for cat in names:
  actual='YouTube with residual' if cat=='YouTube + residual' else cat
  smooth(ax,m.loc[m.category.eq(actual)],y,colors[cat],cat)
 for cat,style in [('Plugin original','--'),('YouTube original',':')]:
  baseline=m.loc[m.category.eq(cat)].groupby('participant')[y].mean().mean()
  ax.axhline(baseline,color=colors[cat],ls=style,lw=2)
 ax.set(title=title,ylabel='Rating (0–100)',xlabel='Signed edit coefficient α',ylim=(-3,103))
items=names+['Plugin original','YouTube original'];legend_families(f,items,y=-.23,ncol=3)
save(f,'phase1_naturalness_artefacts')

# 3. XP2 per-source directional diagnostics avoids confusing a contrast with two pole gains.
r=o['rhos'];f,axs=plt.subplots(2,2,figsize=(9.5,6.9),sharex=True,sharey=True,layout='constrained')
for ax,fam in zip(axs.flat,families):
 for style,marker in [('context','o'),('word','^')]:
  g=r.loc[r.family.eq(fam)&r['style'].eq(style)]
  sns.scatterplot(data=g,x='calm_rho',y='angry_rho',color=colors[labels[fam]],marker=marker,s=35,alpha=.9,ax=ax,legend=False)
 ax.axhline(0,color='.5',lw=.8);ax.axvline(0,color='.5',lw=.8)
 ax.axvspan(-1,0,ymin=.5,ymax=1,color='#2FB877',alpha=.09)
 ax.set(title=labels[fam],xlabel='',ylabel='',xlim=(-1.03,1.03),ylim=(-1.03,1.03))
[ax.set_xlabel('Spearman ρ: α vs. calm-pole score') for ax in axs[-1,:]];f.supylabel('Spearman ρ: α vs. angry-pole score')
f.legend(handles=[Line2D([],[],marker=k,color='.3',ls='',label=l) for k,l in [('o','Adjective + footsteps'),('^','Adjective alone')]],loc='outside lower center',ncol=2,frameon=False)
save(f,'emotion_objective_directions')

# Exact 8 × 8 grid helpers retained from phase2_analysis.
import grid_functions
grid_functions.CACHED_GRID_PATHS = [Path(v) for v in p['phase2']['audio_features'].loc[lambda d:d.kind.eq('grid') & d.grid_version.eq('Turchet_baseline_pk1p2_v1'), 'path']]
ns = {'turchet_grid_coordinates':grid_functions.turchet_grid_coordinates, 'draw_turchet_grid':grid_functions.draw_turchet_grid}

# 4. Phase 2 emotion shifts and observed Turchet grid.
m=p['phase2']['main'];grid=m.loc[m.pool.eq('turchet') & m.turchet_playback_version.eq('Turchet_baseline_pk_rebuilt_v2')].copy();grid,coords=ns['turchet_grid_coordinates'](grid)
f,ax=plt.subplots(figsize=(7.8,4.9),layout='constrained')
for cat in names:
 actual='YouTube with residual' if cat=='YouTube + residual' else cat
 smooth(ax,m.loc[m.category.eq(actual)],'Edit minus original',colors[cat],cat)
ax.axhline(0,color='#485569',lw=1);ax.set(title='Perceived emotional change',xlabel='Signed edit coefficient α',ylabel='Emotion rating: edit − original',ylim=(-20,25))
legend_families(f)
save(f,'phase2_emotion')
f,ax=plt.subplots(figsize=(8.6,7.5),layout='constrained')
ns['draw_turchet_grid'](grid,'Edit minus original',ax,'Turchet grid · rebuilt playback version')
lim=float(np.ceil(grid.groupby(['PK index','H2H index','participant'])['Edit minus original'].mean().groupby(['PK index','H2H index']).mean().abs().max()/5)*5)
ax.collections[0].set_cmap('RdBu_r');ax.collections[0].set_clim(-lim,lim)
for annotation in ax.texts:
 annotation.set_fontsize(10.5)
 value=float(annotation.get_text().split('\n')[0]);annotation.set_color('white' if abs(value)>lim*.7 else '#14202D')
ax.collections[0].colorbar.set_label('Mean emotion rating: target − reference')
save(f,'phase2_turchet_grid')

# 5. Detection validity and low-level changes; exact production waveforms.
a=p['phase2'];features=a['audio_features'];gf=features.loc[features.kind.eq('grid') & features.grid_version.eq('Turchet_baseline_pk_rebuilt_v2')]
f,axs=plt.subplots(2,2,figsize=(10.8,7.1),layout='constrained')
sourcecolors=dict(zip(sorted(features.source.unique()),['#0072B2','#E66100','#009E73','#C026A0','#D62728','#7040C6']))
for source,g in gf.groupby('source'):
 sns.scatterplot(data=g,x='h2h_known',y='h2h_ms',s=18,alpha=.85,color=sourcecolors[source],ax=axs[0,0],legend=False)
 sns.scatterplot(data=g,x='pk_known',y='pk_turchet_paper_db',s=18,alpha=.85,color=sourcecolors[source],ax=axs[0,1],legend=False)
lims=[gf.h2h_known.min(),gf.h2h_known.max()];axs[0,0].plot(lims,lims,color='.25',ls='--',lw=1)
axs[0,0].set(title='A. Cadence validation on grids',xlabel='Known H2H (ms)',ylabel='Detected H2H (ms)')
axs[0,1].set(title='B. Rebuilt grid: windowed PK',xlabel='Filename PK setting (dB)',ylabel='Windowed PK (paper equation units)')
for source,g in a['alpha_audio_predictions'].groupby('source'):
 for ax,y in [(axs[1,0],'delta_i'),(axs[1,1],'delta_f')]:
  sns.scatterplot(data=g.loc[g.alpha.between(-20,20)],x='alpha',y=y,s=22,alpha=.8,color=sourcecolors[source],ax=ax,legend=False)
for ax,title,label in [(axs[1,0],'C. Intensity change from center','Δ windowed PK (paper units)'),(axs[1,1],'D. Cadence change from center','Δ steps per second (Hz)')]:
 ax.axhline(0,color='.5',lw=.8);ax.set(title=title,xlabel='Signed edit coefficient α',ylabel=label,xlim=(-20,20))
f.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=s.replace('_',' / ')) for s,c in sourcecolors.items()],loc='outside lower center',ncol=2,frameon=False,fontsize=9.5)
save(f,'phase2_acoustic_features')

# 6. Model error and transfer residual: OOF grid versus alpha fitted on all grids.
g=a['grid_trials'];at=a['alpha_trials'];f,axs=plt.subplots(2,1,figsize=(7.8,9.0),layout='constrained')
sns.scatterplot(data=g,x='cv_prediction',y='observed',hue='source',palette=sourcecolors,alpha=.65,s=20,legend=False,ax=axs[0],rasterized=True)
axs[0].plot([-100,100],[-100,100],color='.4',ls='--',lw=1)
axs[0].set(title=f'A. Held-out rebuilt grid (n={len(g):,})',xlabel='Predicted target − reference',ylabel='Observed target − reference',xlim=(-105,105),ylim=(-105,105))
lo,hi=g.residual.quantile([.025,.975]);axs[1].axhspan(lo,hi,color='#94A3B8',alpha=.16)
for source,t in at.groupby('source'):
 sns.scatterplot(data=t,x='alpha',y='residual',s=24,alpha=.8,color=sourcecolors[source],legend=False,ax=axs[1])
axs[1].axvline(0,color='.5',lw=.8);axs[1].axhline(0,color='.4',lw=.9)
coef=np.polyfit(at.alpha,at.residual,1);xx=np.array([at.alpha.min(),at.alpha.max()]);axs[1].plot(xx,np.polyval(coef,xx),color='.25',lw=1.4,ls='--')
axs[1].set(title=f'B. Alpha residuals ({at.path.nunique()} WAVs, {len(at)} ratings)',xlabel='Signed edit coefficient α',ylabel='Observed − grid-model prediction')
f.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=s.replace('_',' / ')) for s,c in sourcecolors.items()],loc='outside lower center',ncol=2,frameon=False,fontsize=9.5)
save(f,'phase2_model_and_residuals')

# 7. XP3: preserve explicit provisional state and denominators.
x=o['xp3'];s=x.groupby(['stimulus_family','original_relative_path'],as_index=False)[['cosine_original_edit','cosine_original_reverse','cosine_recovery']].median()
f,axs=plt.subplots(2,1,figsize=(7.8,8.5),layout='constrained')
for fam in families:
 h=s.loc[s.stimulus_family.eq(fam)]
 sns.scatterplot(data=h,x='cosine_original_edit',y='cosine_original_reverse',color=colors[labels[fam]],s=46,alpha=.9,legend=False,ax=axs[0])
 view=x.loc[x.stimulus_family.eq(fam) & x.alpha.between(-20,20)]
 t=alpha_summary(view,'cosine_recovery','XP3 '+labels[fam],True)
 axs[1].plot(t.alpha,t.value,'o-',ms=3,lw=1.5,color=colors[labels[fam]],label=labels[fam])
xmin,xmax=s.cosine_original_edit.min(),s.cosine_original_edit.max();ymin,ymax=s.cosine_original_reverse.min(),s.cosine_original_reverse.max()
axs[0].plot([min(xmin,ymin)-.03,max(xmax,ymax)+.03],[min(xmin,ymin)-.03,max(xmax,ymax)+.03],ls='--',color='#485569',lw=1)
axs[0].set(title='A. One median per source',xlabel='Cosine to original: forward edit',ylabel='Cosine to original: reverse pass',xlim=(xmin-.03,xmax+.03),ylim=(ymin-.03,ymax+.03))
axs[1].axhline(0,lw=.8,color='.4');axs[1].set(title='B. Change in similarity after reverse pass',xlabel='Forward edit coefficient α',ylabel='Reverse − forward cosine to original',xlim=(-12,12))
f.suptitle(f'Reverse-edit export: {len(x):,} recordings',fontsize=11)
legend_families(f,y=-.18)
save(f,'identity_objective_provisional')

# 8. Phase 3 conditional preservation; background Plugin n too sparse for curves.
m=p['phase3']['main'];f,axs=plt.subplots(3,1,figsize=(7.8,10.4),sharex=True,sharey=True,layout='constrained')
for ax,y,title in zip(axs,['ground_type','walker_identity','environment'],['Same ground','Same walker','Same background']):
 for cat in names:
  actual='YouTube with residual' if cat=='YouTube + residual' else cat
  z=m.loc[m.category.eq(actual)]
  if y=='environment' and cat.startswith('Plugin'):continue
  smooth(ax,z,y,colors[cat],cat)
 ax.set(title=title,xlabel='Signed edit coefficient α',ylim=(-3,103),xlim=(-12,12))
[ax.set_ylabel('Similarity rating (0–100)') for ax in axs]
legend_families(f,y=-.20)
save(f,'phase3_preservation')

# 9. Selected objective-subjective associations (one trial per dot).
comparisons=[('phase1','plausibilite','xp1_gmm_log_likelihood','Naturalness','GMM log likelihood'),
 ('phase1','integrite','xp1_gmm_log_likelihood','Recording artefacts','GMM log likelihood'),
 ('phase2','Edit','xp2_clap_cosine_adjective_only_angry_minus_calm','Emotion of target','CLAP angry − calm'),
 ('phase2','Edit minus original','xp2_clap_cosine_delta_from_original_adjective_only_angry_minus_calm','Emotion: target − reference','Δ CLAP angry − calm'),
 ('phase3','ground_type','xp3_clap_cosine_original_to_forward_edit','Same ground','CLAP original / forward cosine'),
 ('phase3','walker_identity','xp3_clap_cosine_original_to_forward_edit','Same walker','CLAP original / forward cosine'),
 ('phase3','environment','xp3_clap_cosine_original_to_forward_edit','Same background','CLAP original / forward cosine')]
for phase in ['phase1','phase2','phase3']:
 selected=[row for row in comparisons if row[0]==phase]
 f,axs=plt.subplots(len(selected),1,figsize=(7.8,4*len(selected)),layout='constrained')
 for ax,(_,y,x,yl,xl) in zip(axs,selected):
  d=p[phase]['matched_objective'].dropna(subset=[x,y])
  for fam,h in d.groupby('Sound family'):
   key=fam.replace('Turchet baseline','Turchet')
   if key.startswith('Turchet'):key='Turchet'
   if key.endswith(' original'):key=key[:-9]
   color=colors.get(key,'#485569')
   sns.scatterplot(data=h,x=x,y=y,alpha=.5,s=14,linewidth=0,color=color,legend=False,ax=ax,rasterized=True)
  rho=d[x].rank().corr(d[y].rank());pearson=d[x].corr(d[y])
  beta=np.polyfit(d[x].to_numpy(float),d[y].to_numpy(float),1)
  segment=np.array([d[x].min(),d[x].max()])
  ax.plot(segment,np.polyval(beta,segment),color='#151515',lw=2.3,ls='--',label='Pooled linear regression',zorder=5)
  ax.set(title=f'{yl} · n={len(d):,}\nSpearman ρ = {rho:.2f}   |   Pearson r = {pearson:.2f}',xlabel=xl,ylabel=yl)
 legend_families(f,items=names+(['Turchet'] if phase=='phase2' else []))
 save(f,'objective_subjective_alignment_'+phase)
pd.DataFrame(audit).to_csv(OUT/'tables/figure_smoothing_support.csv',index=False)
