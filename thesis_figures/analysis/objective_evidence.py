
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
import json,pickle
import pandas as pd
import numpy as np
ROOT=Path.cwd(); BASE=_REPO / 'evaluation/objective/study_experiment_results'
T=BASE/'tables';OUT=_OUT / 'tables'
xp1=pd.read_csv(T/'xp1_plausibility.csv'); xp2=pd.read_csv(T/'xp2_slider_effect.csv')
full=BASE/'xp3_identity_preservation/reverse_similarity.csv'
xp3=pd.read_csv(T/('xp3_identity_preservation.csv' if full.exists() else 'xp3_identity_preservation_provisional.csv'))
calm=['soft','gentle','steady','mellow','soothing','relaxed','calm','tranquil','pleasant','easygoing']
angry=['violent','angry','ferocious','aggressive','crazed','maniacal','explosive','panicky','shrill','rushed']
originals=xp2.loc[xp2.file_role.eq('original')].set_index('relative_path')
edits=xp2.loc[xp2.file_role.eq('edit')].copy()
for style,prefix in [('context','sim_'),('word','sim_word_')]:
 for pole,words in [('calm',calm),('angry',angry)]:
  cols=[prefix+w for w in words]; column=f'{pole}_{style}'
  originals[column]=originals[cols].mean(axis=1)
  edits[column]=edits[cols].mean(axis=1)
  edits['delta_'+column]=edits[column]-edits.original_relative_path.map(originals[column])
 edits[f'delta_contrast_{style}']=edits[f'delta_angry_{style}']-edits[f'delta_calm_{style}']
rows=[]
for (family,source),g in edits.loc[edits.alpha.between(-10,10)].groupby(['stimulus_family','original_relative_path']):
 for style in ['context','word']:
  rows.append(dict(family=family,source=source,style=style,n=len(g),
    calm_rho=g.alpha.rank().corr(g[f'calm_{style}'].rank()),angry_rho=g.alpha.rank().corr(g[f'angry_{style}'].rank()),
    contrast_rho=g.alpha.rank().corr(g[f'delta_contrast_{style}'].rank())))
rhos=pd.DataFrame(rows);rhos.to_csv(OUT/'objective_semantic_source_correlations.csv',index=False)
baselines=[]
for name,families in [('Plugin originals',['plugin','plugin_turchet_center']),('YouTube originals',['youtube','youtube+residual'])]:
 g=xp1.loc[xp1.file_role.eq('original') & xp1.stimulus_family.isin(families)]
 baselines.append(dict(name=name,n=len(g),median=float(g.log_likelihood.median())))
history=pd.read_csv(BASE/'xp1_plausibility/turchet_synthetic_baseline_scores.csv')
baselines.append(dict(name='Historical Turchet references',n=len(history),median=float(history.xp1_full_gmm_log_likelihood.median())))
sem=rhos.groupby(['family','style']).agg(sources=('source','size'),median_calm_rho=('calm_rho','median'),median_angry_rho=('angry_rho','median'),median_contrast_rho=('contrast_rho','median')).reset_index()
sem['both_expected']=[int(((g.calm_rho<0)&(g.angry_rho>0)).sum()) for _,g in rhos.groupby(['family','style'])]
loop=xp3.groupby(['stimulus_family','original_relative_path'])[['cosine_original_edit','cosine_original_reverse','cosine_recovery']].median()
loop_summary=loop.groupby('stimulus_family').agg(sources=('cosine_recovery','size'),median_forward=('cosine_original_edit','median'),median_reverse=('cosine_original_reverse','median'),median_recovery=('cosine_recovery','median'),fraction_improving=('cosine_recovery',lambda x:(x>0).mean()))
xp1_summaries=[]
for family,g in xp1.loc[xp1.file_role.eq('edit')].groupby('stimulus_family'):
 for label,view in [('all',g),('abs_alpha_le10',g.loc[g.alpha.between(-10,10)]),('alpha_ge10',g.loc[g.alpha.ge(10)]),('alpha_le_minus10',g.loc[g.alpha.le(-10)])]:
  xp1_summaries.append(dict(family=family,window=label,n=len(view),median=float(view.log_likelihood.median()),rho=view.alpha.rank().corr(view.log_likelihood.rank())))
full_contrast=edits.groupby(['stimulus_family','original_relative_path'])[['alpha','delta_contrast_word','delta_contrast_context']].apply(lambda g:pd.Series({'word':g.alpha.rank().corr(g.delta_contrast_word.rank()),'context':g.alpha.rank().corr(g.delta_contrast_context.rank())})).groupby(level=0).median()
full_contrast.to_csv(OUT/'objective_semantic_fullrange_correlations.csv')
result=dict(fullrange_contrast_median_rhos=full_contrast.to_dict('index'),xp1_baselines=baselines,xp1_summary=xp1_summaries,semantic=sem.to_dict('records'),
            loop_provisional=not full.exists(),loop_n=len(xp3),loop_by_family=xp3.stimulus_family.value_counts().to_dict(),loop=loop_summary.to_dict('index'))
(OUT/'objective_evidence_summary.json').write_text(json.dumps(result,indent=2))
with open(str(_WORK / 'objective_evidence.pkl'),'wb') as f:pickle.dump(dict(xp1=xp1,xp2=edits,originals=originals,xp3=xp3,rhos=rhos,baselines=baselines),f)
print(json.dumps(result,indent=2))
