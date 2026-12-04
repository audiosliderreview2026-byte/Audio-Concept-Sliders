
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
import json,pickle,hashlib,zipfile,shutil
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
root=_OUT;s=json.loads((root/'tables/evidence_summary.json').read_text());old=json.loads((root/'tables/previous_evidence_summary.json').read_text()) if (root/'tables/previous_evidence_summary.json').exists() else {};from plot_inputs import load_inputs
p = load_inputs()['p'] if _os.environ.get('THESIS_PLOT_INPUTS') else pickle.load(open(str(_WORK / 'subjective_evidence.pkl'),'rb'))
comparisons=[('phase1','plausibilite','Naturalness','GMM log likelihood'),('phase1','integrite','Recording artefacts','GMM log likelihood'),('phase2','Edit','Target emotion','CLAP angry minus calm'),('phase2','Edit minus original','Emotional change','Change in CLAP contrast'),('phase3','ground_type','Same ground','CLAP original to forward'),('phase3','walker_identity','Same walker','CLAP original to forward'),('phase3','environment','Same background','CLAP original to forward')]
rows=[]
for phase,field,label,metric in comparisons:
 for r in s[phase]['objective_correlations']:
  if r['rating']==field:rows.append(dict(phase=phase,outcome=label,metric=metric,family=r['family'],n=r['n'],rho=r['rho'],pearson=r['pearson']))
d=pd.DataFrame(rows)
d['family']=d['family'].replace({'Plugin':'Walker2 diverse','Plugin grid centers':'Walker2 shared','YouTube separated':'Youtube isolated','YouTube + residual':'Youtube with background','YouTube with residual':'Youtube with background','Plugin original':'Walker2 original','YouTube original':'Youtube original'})
d.to_csv(root/'tables/objective_perceptual_correlations.csv',index=False)
# An explicit category breakdown prevents pooled associations masking family differences.
sns.set_theme(style='white',context='paper',font_scale=1.1)
for phase in ['phase1','phase2','phase3']:
 h=d.loc[d.phase.eq(phase)];order=h.outcome.drop_duplicates().tolist();families=h.family.drop_duplicates().tolist();families=['All']+[f for f in families if f!='All']
 values=h.pivot(index='outcome',columns='family',values='rho').reindex(index=order,columns=families);counts=h.pivot(index='outcome',columns='family',values='n').reindex_like(values)
 ann=values.copy().astype(object)
 for y,x in np.ndindex(values.shape):ann.iloc[y,x]=f'{values.iloc[y,x]:+.2f}\nn={int(counts.iloc[y,x])}' if np.isfinite(values.iloc[y,x]) else ''
 fig,ax=plt.subplots(figsize=(max(8,len(families)*1.2),2+len(order)*.95),layout='constrained')
 sns.heatmap(values,mask=values.isna(),annot=ann,fmt='',cmap='RdBu_r',vmin=-1,vmax=1,center=0,linewidths=.7,annot_kws={'fontsize':10},cbar_kws={'label':'Spearman ρ'},ax=ax)
 ax.set(xlabel='',ylabel='',title=phase.replace('phase','Phase ')+' · objective–perceptual correlation by sound family');ax.set_xticklabels(ax.get_xticklabels(),rotation=30,ha='right')
 fig.savefig(root/'fig'/('objective_perceptual_correlations_'+phase+'_families.pdf'),bbox_inches='tight');fig.savefig(root/'fig'/('objective_perceptual_correlations_'+phase+'_families.png'),bbox_inches='tight',dpi=180);plt.close(fig)
notes=['# Numerical snapshot checklist','','The chapter has not been edited. These figures use the de-identified response snapshot, with the same completed-session and internal-test metadata selection rules. All quality-flagged completed sessions remain included.','', '## Cohort and rating changes','', '| Phase | Completed sessions, previous → current | Main trials, previous → current | Available sliders now | Correct attention checks |','|---|---|---|---|---|']
for phase in ['phase1','phase2','phase3']:
 a=old.get(phase,{});b=s[phase];previous_trials=format(a['main_trials'],',') if 'main_trials' in a else 'not supplied';notes.append(f"| {phase} | {a.get('participants','not supplied')} → {b['participants']} | {previous_trials} → {b['main_trials']:,} | {b['slider_counts']} | {b['attention_correct']}/{b['attention_recorded']} |")
notes+=['','## Further numbers to check in the prose','',f"- Total main trials: {sum(s[x]['main_trials'] for x in ['phase1','phase2','phase3']):,}."]
for phase in ['phase1','phase2','phase3']:
 b=s[phase];t=b['timing'];notes.extend([f"- {phase}: gate pass {b['heard_percent']:.2f}%; median elapsed {t['elapsed_min']['median']:.2f} min (range {t['elapsed_min']['min']:.2f}–{t['elapsed_min']['max']:.2f}); median of participant answer medians {t['median_answer_s']['median']:.2f} s; trial medians {t['median_trial_s']['median']:.2f} s.",f"  Repeat absolute changes: {b['repeat_abs_medians']}; comparable repeat counts: {b['repeat_counts']}.",f"  Mean/median/count by sound category: see evidence_summary.json → {phase} → ratings_by_category."])
model=s['model'];notes+=['', '## Refit acoustic model','',f"- Rebuilt-grid participants: {model['n_grid_participants']}; grid ratings: {model['n_grid_ratings']}; alpha ratings: {model['n_alpha_ratings']} on {model['n_alpha_unique_clips']} unique WAVs.",f"- Parameters: {model['parameters']}; held-out RMSE {model['rmse_cv']:.3f}; zero-change RMSE {model['rmse_zero']:.3f}.",f"- Grid error band: {model['grid_error_quantiles']}; outside global/local band: {model['alpha_outside_grid_error']}/{model['alpha_outside_local_error']}.",'- All residual estimates and 95% participant-bootstrap intervals: tables/phase2_residual_bootstrap.csv.','- Updated quadrant percentages: evidence_summary.json → model → bootstrap. They count ratings, not unique WAVs.','- Refits by grid version and leave-one-participant/source-out ranges: tables/model_version_sensitivity.csv.','', '## Objective–perceptual matches','', '| Phase | Outcome | Matched ratings | Spearman rho |','|---|---|---:|---:|']
for r in d.loc[d.family.eq('All')].itertuples():notes.append(f'| {r.phase} | {r.outcome} | {r.n:,} | {r.rho:.3f} |')
notes+=['','Category-specific n and rho are in objective_perceptual_correlations.csv and the three category heatmaps. The full objective_evidence_summary.json records the exact objective export coverage. Do not infer fresh neural scoring from this refresh: it reuses available XP123 metric exports.','', '## Figure layout changes','', '- GMM baseline legend is stacked vertically to prevent text collision.','- Preservation curves use alpha −12 to +12 as requested; summaries retain the same analysis inclusion window. This is axis framing, not outlier removal.','- Ground is now included as the first panel of phase 3 metric alignment.','- PDF text/curves remain vector; dense point clouds are rasterized.','- The three source-family correlation matrices show pooled and within-family correlations side by side.','- External metric coverage and conditional slider availability can make matched n lower than total available ratings. No correlations are substituted across playback versions.']
(root/'TEXT_UPDATES.md').write_text('\n'.join(notes))
tex=[r'% Standalone insertion suggestions. Figure labels are intentionally unique.',r'% Requires graphicx and booktabs. Copy the accompanying PDFs to fig/.','']
for phase,description in [('phase1','naturalness and recording artefacts'),('phase2','absolute emotional impression and its change from the reference'),('phase3','ground, walker and background preservation')]:
 h=d.loc[d.phase.eq(phase)&d.family.eq('All')]
 tex += [r'\paragraph{}',f'The correspondence between automatic measurements and {description} is assessed on matched main-trial ratings (Figure~\\ref{{fig:updated_alignment_{phase}}}). Each point retains its original sound identity and playback version. Available sample sizes differ across outcomes because of questionnaire gates and metric coverage.',r'\begin{figure}[p]',r'\centering',r'\includegraphics[width=\linewidth,height=.76\textheight,keepaspectratio]{fig/objective_subjective_alignment_'+phase+'.pdf}',r'\caption{'+description.capitalize()+r' against the corresponding objective measurements. Each point is one available main-trial rating, colored by sound family. Panel titles report matched sample sizes, pooled Spearman rank correlation and Pearson linear correlation. The black dashed segment is an ordinary least-squares regression of subjective rating on objective score fitted jointly to all displayed categories, over the observed objective range. It is descriptive; no independence-based confidence band or significance test is implied. Original and edited recordings are retained where defined by the outcome. These are descriptive associations: repeated participants, sources and temporal excerpts do not constitute independent replications.}',r'\label{fig:updated_alignment_'+phase+'}',r'\end{figure}',r'\paragraph{}']
 values='; '.join(f"{r.outcome.lower()}: $\\rho={r.rho:.2f}$, Pearson $r={r.pearson:.2f}$, $n={r.n:,}$" for r in h.itertuples())
 interpretation={'phase1':'The positive naturalness association and negative artefact association are in the expected directions but remain small, so embedding typicality captures only part of perceived recording quality.','phase2':'The absolute emotional score has a stronger pooled association than the original-relative change. Source-relative change is nevertheless the comparison most directly tied to the editing objective; a strong ordering with alpha does not guarantee precise prediction of an individual judgment.','phase3':'The similar positive associations across ground, walker and background support perceptual relevance while indicating that CLAP similarity is not specific to one preserved attribute. Background ratings additionally concern a smaller, gated subset.'}[phase]
 tex += ['The updated pooled associations are '+values+'. '+interpretation+' Their dispersion and family-dependent coverage should be considered alongside the aggregate coefficients. A correlation in the expected direction establishes association rather than calibrated prediction or agreement between scales.','']
tex += [r'\paragraph{}',r'The family-specific summaries (Figures~\ref{fig:updated_families_phase1}--\ref{fig:updated_families_phase3}) distinguish pooled correspondence from relationships within source conditions. Differences between these values can reflect source composition, response range and sampling as well as metric sensitivity. No independence-based significance test is attached to these coefficients. Most edited-audio objective scores describe ten-second recordings, whereas listeners rated five-second excerpts; two excerpts can therefore share an objective value. Exact-excerpt scoring and held-out participant/source prediction remain necessary before replacing listening judgments with these metrics.','']
for phase in ['phase1','phase2','phase3']:
 tex += [r'\begin{figure}[htbp]',r'\centering',r'\includegraphics[width=\linewidth]{fig/objective_perceptual_correlations_'+phase+'_families.pdf}',r'\caption{'+phase.replace('phase','Phase ')+r' objective--perceptual associations by sound family. Cells show Spearman $\rho$ and the number of matched ratings. The color scale is fixed at $[-1,1]$; blank cells denote unavailable or undefined correlations, not zero correspondence.}',r'\label{fig:updated_families_'+phase+'}',r'\end{figure}','']
(root/'metric_alignment_insertions.tex').write_text('\n'.join(tex))
(root/'tables/input_snapshot.json').write_text(json.dumps(dict(snapshot_modified=__import__('datetime').datetime.fromtimestamp((_REPO / 'data/subjective/results_anonymized.sqlite').stat().st_mtime).isoformat(),bytes=(_REPO / 'data/subjective/results_anonymized.sqlite').stat().st_size,selection='Completed main-trial counts, named pilot exclusions; no quality-based exclusion'),indent=2))
with zipfile.ZipFile(root/'updated_figures_and_notes.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for f in sorted((root/'fig').glob('*.pdf')):z.write(f,'fig/'+f.name)
 for name in ['TEXT_UPDATES.md','metric_alignment_insertions.tex']:z.write(root/name,name)
 for f in (root/'tables').glob('*.csv'):z.write(f,'tables/'+f.name)
print('Created category correlations, text checklist, LaTeX paragraphs and upload ZIP.')
