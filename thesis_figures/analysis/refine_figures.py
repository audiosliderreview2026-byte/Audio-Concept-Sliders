"""Presentation alternatives and sensitivity audit; no participant exclusion in primary plots."""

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


exec(compile(open(_SCRIPT_DIR / 'make_figures.py', encoding='utf-8').read(),'make_figures.py','exec'))
# Comparison sheet: identical input points/binning; only visual summary changes.
fig,axes=plt.subplots(3,2,figsize=(11,11),layout='constrained')
for row,(phase,y,title) in enumerate([('phase1','plausibilite','Naturalness'),('phase2','Edit minus original','Emotion shift'),('phase3','ground_type','Same ground')]):
 m=p[phase]['main']
 for cat in names:
  actual='YouTube with residual' if cat=='YouTube + residual' else cat
  h=m.loc[m.category.eq(actual)&m.alpha.between(-20,20)]
  t=alpha_summary(h,y,'Alternative '+phase+' '+cat)
  if t.empty:continue
  for ax in axes[row]:ax.plot(t.alpha,t.value,'o',ms=3,color=colors[cat])
  axes[row,0].plot(t.alpha,t.value,color=colors[cat])
  if len(t)>=5:
   spline=make_smoothing_spline(t.alpha.to_numpy(),t.value.to_numpy())
   xx=np.linspace(t.alpha.min(),t.alpha.max(),180);axes[row,1].plot(xx,spline(xx),color=colors[cat])
  else:axes[row,1].plot(t.alpha,t.value,color=colors[cat])
 for ax,method in zip(axes[row],['Connected quantile means','GCV smoothing spline']):ax.set(title=title+' · '+method,xlabel='α',ylabel='Rating points',xlim=(-20,20))
legend_families(fig,y=-.07);save(fig,'sensitivity_summary_methods')
# Full-range figures preserve every finite alpha, without a magnitude cutoff.
fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
for ax,(phase,y,title) in zip(axes.flat,[('phase1','plausibilite','Naturalness'),('phase1','integrite','Artefacts'),('phase2','Edit minus original','Emotion shift'),('phase3','ground_type','Same ground'),('phase3','walker_identity','Same walker'),('phase3','environment','Same background')]):
 m=p[phase]['main']
 for cat in names:
  actual='YouTube with residual' if cat=='YouTube + residual' else cat
  h=m.loc[m.category.eq(actual)].dropna(subset=['alpha',y])
  if phase=='phase3' and y=='environment' and cat.startswith('Plugin'):continue
  sns.scatterplot(data=h,x='alpha',y=y,color=colors[cat],alpha=.3,s=7,linewidth=0,ax=ax,rasterized=True)
  t=alpha_summary(h,y,'Full range '+phase+' '+y+' '+cat)
  if not t.empty:ax.plot(t.alpha,t.value,'o-',ms=3,color=colors[cat])
 ax.axvspan(-20,20,color='.5',alpha=.06);ax.set(title=title,xlabel='α · full observed range',ylabel='Rating points')
legend_families(fig,y=-.12);save(fig,'sensitivity_full_alpha')
# Direct objective semantic contrast, complementary to the pole-direction diagnostic.
fig,axes=plt.subplots(2,1,figsize=(7.8,8),layout='constrained')
for ax,field,title in zip(axes,['delta_contrast_word','delta_contrast_context'],['Adjectives alone','Adjectives + footsteps']):
 for fam in families:smooth(ax,o['xp2'].loc[o['xp2'].stimulus_family.eq(fam)],field,colors[labels[fam]],labels[fam],objective=True)
 ax.axhline(0,color='.4',lw=1);ax.set(title=title,xlabel='Signed edit coefficient α',ylabel='Δ CLAP angry − calm')
legend_families(fig,y=-.2);save(fig,'emotion_objective_contrast')
# Revised-grid residual: exactly the same eligible trials in observed and predicted curves.
a=p['phase2'];at=a['alpha_trials'];g=a['grid_trials']
fig,axes=plt.subplots(2,1,figsize=(7.8,8.5),layout='constrained')
h=at.assign(category='Centers')
for field,col,label in [('observed','#E66100','Observed emotional shift'),('prediction','#7040C6','Grid-model prediction'),('residual','#0072B2','Residual')]:
 t=alpha_summary(h.loc[h.alpha.between(-10,10)],field,'Matched centers '+field)
 axes[0].plot(t.alpha,t.value,'o-',ms=3,color=col,label=label)
 axes[0].fill_between(t.alpha,t.ci_low,t.ci_high,color=col,alpha=.14)
axes[0].set(title='A. Matched eligible center edits',xlim=(-10,10),xlabel='α',ylabel='Rating points');axes[0].legend(frameon=False,fontsize=8)
means=at.groupby(['path','source','alpha'],as_index=False).residual.mean()
sns.scatterplot(data=means,x='alpha',y='residual',hue='source',palette=sourcecolors,s=24,alpha=.8,legend=False,ax=axes[1],rasterized=True)
t=alpha_summary(h,'residual','Pooled revised residual')
axes[1].plot(t.alpha,t.value,'o-',color='#0072B2',ms=3);axes[1].fill_between(t.alpha,t.ci_low,t.ci_high,color='#0072B2',alpha=.15)
axes[1].set(title=f'B. Mean per WAV · {len(means)} clips',xlabel='α',ylabel='Residual rating points')
for ax in axes:ax.axhline(0,color='.4',lw=1)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=s.replace('_',' / ')) for s,c in sourcecolors.items()],loc='outside lower center',ncol=2,frameon=False,fontsize=9.5)
save(fig,'phase2_matched_residual')
if not _os.environ.get('THESIS_PLOT_INPUTS'):
 # Sensitivity estimates: fixed data rules, no outcome-based exclusion.
 rows=[]
 for phase in ['phase1','phase2','phase3']:
  m=p[phase]['main']; outcomes=['plausibilite','integrite'] if phase=='phase1' else ['Edit minus original'] if phase=='phase2' else ['ground_type','walker_identity','environment']
  views={'All completed':m,'Without U8 (diagnostic only)':m.loc[m.participant.ne('U8')]}
  if phase=='phase1':views['Recorded level version']=m.loc[m.audio_level_version.notna()]
  for name,view in views.items():
   for window in ['Full','±20']:
    h=view if window=='Full' else view.loc[view.alpha.between(-20,20)]
    for field in outcomes:
     d=h.dropna(subset=['alpha',field]);rows.append(dict(phase=phase,selection=name,window=window,outcome=field,n=len(d),signed_rho=d.alpha.rank().corr(d[field].rank()),magnitude_rho=d.alpha.abs().rank().corr(d[field].rank())))
 pd.DataFrame(rows).to_csv(OUT/'tables/sensitivity_estimates.csv',index=False)
 # Compare acoustic models by actual playback version, never replacing heard WAVs.
 model_rows=[];lookup=a['usable_features'].set_index('path')
 for trial in p['phase2']['main'].loc[lambda d:d.pool.isin(['turchet','walker_shared'])].itertuples():
  ref=trial.reference['audioPath'];target=trial.transformed['audioPath']
  if ref not in lookup.index or target not in lookup.index:continue
  r=lookup.loc[ref];t=lookup.loc[target]
  model_rows.append(dict(participant=trial.participant,path=target,source=t.source,kind=t.kind,coordinate=t.coordinate,grid_version=t.grid_version,alpha=t.alpha,delta_i=t.pk_turchet_paper_db-r.pk_turchet_paper_db,delta_f=t.frequency_hz-r.frequency_hz,observed=trial.Edit-trial.Original))
 models=pd.DataFrame(model_rows).replace([np.inf,-np.inf],np.nan).dropna(subset=['delta_i','delta_f','observed']);import phase2_intensity_frequency as ai
 checks=[]
 for version in ['Turchet_baseline_pk1p2_v1','Turchet_baseline_pk_rebuilt_v2']:
  grid=models.loc[models.kind.eq('grid')&models.grid_version.eq(version)];alpha=models.loc[models.kind.eq('alpha')&models.participant.isin(grid.participant)].copy()
  beta=ai.fit(grid);alpha['residual']=alpha.observed-ai.predict(beta,alpha.delta_i,alpha.delta_f)
  checks.append(dict(selection=version,people=grid.participant.nunique(),n_grid=len(grid),n_alpha=len(alpha),a=beta[0],b=beta[1],rho=alpha.alpha.rank().corr(alpha.residual.rank()),slope=np.polyfit(alpha.alpha,alpha.residual,1)[0],intended_percent=100*(alpha.alpha*alpha.residual>0).mean()))
  if version.endswith('v2'):
   for kind in ['participant','source']:
    for omitted in grid[kind].unique():
     gg=grid.loc[grid[kind].ne(omitted)];aa=alpha.loc[alpha[kind].ne(omitted)];bb=ai.fit(gg);rr=aa.observed-ai.predict(bb,aa.delta_i,aa.delta_f)
     checks.append(dict(selection='Leave one '+kind+' out',omitted=omitted,people=gg.participant.nunique(),n_grid=len(gg),n_alpha=len(aa),a=bb[0],b=bb[1],rho=aa.alpha.rank().corr(rr.rank()),slope=np.polyfit(aa.alpha,rr,1)[0],intended_percent=100*(aa.alpha*rr>0).mean()))
 pd.DataFrame(checks).to_csv(OUT/'tables/model_version_sensitivity.csv',index=False)
 pd.DataFrame(audit).to_csv(OUT/'tables/figure_smoothing_support.csv',index=False)
 print('Presentation alternatives and sensitivity audit completed.')
