"""Read notebook analysis cells without changing notebooks or the source database.
Run from the experiment repository root. Private participant-level intermediates
are written to /tmp only; the chapter bundle contains anonymized summaries.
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
import contextlib, io, json, pickle, ast
import nbformat
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path.cwd()
OUT=_OUT
plt.show=lambda: plt.close('all')
private={}
summary={}
for phase in (1,2,3):
    notebook=nbformat.read(_REPO / 'evaluation/subjective' / {1:'phase1_plausibility.ipynb',2:'phase2_emotion.ipynb',3:'phase3_preservation.ipynb'}[phase],as_version=4)
    env={'display':lambda *a,**kw:None}
    cells=[1,4,6,8,22,23] if phase==1 else [1,4,6,8,18,19]
    with contextlib.redirect_stdout(io.StringIO()):
        for idx in cells:
            code=notebook.cells[idx].source.replace('from IPython.display import display','')
            exec(compile(code,f'phase{phase}:cell{idx}','exec'),env)
    main=env['main']; responses=env['responses']; repeats=env['repeats']; attention=env['attention']
    ratings=list(env['LABELS']) if phase!=2 else ['Original','Edit','Edit minus original']
    info={
        'participants':len(env['cohort']),'main_trials':len(main),
        'user_ids':env['cohort'].user_id.tolist(),
        'valid_by_assignment':env['cohort'].valid.value_counts().to_dict(),
        'slider_counts':{r:int(main[r].notna().sum()) for r in ratings},
        'main_by_category':main.category.value_counts().to_dict(),
        'heard_percent':float(main.both_heard.mean()*100),
        'attention_recorded':len(attention),'attention_correct':int(attention.correct.eq(True).sum()),
        'attention_missing':int(attention.correct.isna().sum()),
        'feedback_records':int(responses.section.eq('feedback').sum()),
        'timing':env['timing_summary'].drop(columns='participant').agg(['median','min','max']).to_dict(),
        'repeat_abs_medians':repeats.groupby('question')['shift'].apply(lambda x:x.abs().median()).dropna().to_dict(),
        'repeat_counts':repeats.groupby('question')['shift'].count().to_dict(),
        'heard_by_category':main.groupby('category').both_heard.agg(['mean','count']).to_dict('index'),
        'ratings_by_category':main.groupby('category')[ratings].agg(['mean','median','count']).to_json(),
    }
    contrasts=[]
    for rating, label, metric, metric_label in env['COMPARISONS']:
        for family, group in [('All',env['matched_objective']),*list(env['matched_objective'].groupby('Sound family'))]:
            points=group.dropna(subset=[rating,metric]); x=points[metric];y=points[rating]
            contrasts.append(dict(family=family,rating=rating,metric=metric,n=len(points),rho=x.rank().corr(y.rank()),pearson=x.corr(y)))
    info['objective_correlations']=contrasts
    alpha_rows=[]
    for category,g in [('All edits',main.loc[main.alpha.notna()]),*list(main.loc[main.alpha.notna()].groupby('category'))]:
        g=g.loc[g.alpha.between(-20,20)]
        for rating in (ratings if phase!=2 else ['Edit minus original']):
            rated=g.dropna(subset=[rating])
            alpha_rows.append(dict(category=category,rating=rating,n=len(rated),signed_rho=rated.alpha.rank().corr(rated[rating].rank()),magnitude_rho=rated.alpha.abs().rank().corr(rated[rating].rank())))
    info['alpha_correlations_window20']=alpha_rows
    pd.DataFrame(alpha_rows).to_csv(OUT/'tables'/f'phase{phase}_alpha_correlations.csv',index=False)
    summary[f'phase{phase}']=info
    keep=['main','responses','cohort','timing_summary','attention','repeats','matched_objective','LABELS','COMPARISONS']
    private[f'phase{phase}']={k:env[k] for k in keep}
    env['timing_summary'].to_csv(OUT/'tables'/f'phase{phase}_timing_anonymized.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'tables'/f'phase{phase}_objective_correlations.csv',index=False)
    if phase==2:
        import sys
        sys.path.insert(0,str(ROOT))
        import phase2_intensity_frequency as audio_if
        env.update(audio_if=audio_if, REVIEW_CSV=(_REPO / 'evaluation/subjective/features/phase2_audio_if_review.csv'))
        if _os.environ.get('THESIS_CACHED_FEATURES') == '1':
            def cached_pk(frame, cache_path=None):
                cache = json.loads((_REPO / 'evaluation/subjective/features/phase2_audio_pk_features.json').read_text())
                missing = [v for v in frame.path if v not in cache]
                if missing: raise ValueError(f'Missing measured PK cache for {len(missing)} clips')
                added = pd.DataFrame([{k:v for k,v in cache[path].items() if k != 'signature'} for path in frame.path], index=frame.index)
                return frame.drop(columns=added.columns, errors='ignore').join(added)
            audio_if.add_turchet_pk = cached_pk
            # The notebook reloads the module before reading the cache. Remove only that reload.
            notebook.cells[29].source = notebook.cells[29].source.replace('audio_if = importlib.reload(audio_if)', '')
        exec(compile(notebook.cells[29].source.replace('from IPython.display import Audio, clear_output, display', 'from IPython.display import Audio, clear_output'), 'feature_setup', 'exec'),env)
        env['MODEL_GRID_VERSION']='Turchet_baseline_pk_rebuilt_v2'
        env['reviews']=pd.read_csv(env['REVIEW_CSV']).fillna('')
        env['alpha_audio']=env['audio_features'].loc[env['audio_features'].kind.eq('alpha')]
        tree=ast.parse(notebook.cells[31].source)
        fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='override_cadence')
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'override_cadence','exec'),env)
        with contextlib.redirect_stdout(io.StringIO()):
            for idx in [33,35,37,44,50,52]:
                cell_code = notebook.cells[idx].source
                # pandas 3 can return a StringArray; shuffle an explicit NumPy copy.
                cell_code = cell_code.replace('coords=grid_trials.coordinate.unique()', 'coords=np.array(grid_trials.coordinate.unique(),copy=True)')
                if idx == 33 and _os.environ.get('THESIS_CACHED_FEATURES') == '1':
                    # Recover the predetermined offset from recorded synthesis targets,
                    # never by fitting measured PK against filename values.
                    offsets = env['audio_features'].loc[lambda d:d.grid_version.eq('Turchet_baseline_pk_rebuilt_v2')].eval('pk_target_paper - pk_known').dropna()
                    if offsets.empty or offsets.max()-offsets.min() > 1e-7:
                        raise ValueError('Missing or inconsistent recorded synthesis offset')
                    env['_recorded_manifest'] = {'global_paper_offset': float(offsets.iloc[0])}
                    cell_code = cell_code.replace("json.loads(Path('static/stimulis/segments_5s/Turchet_baseline_pk_rebuilt_v2/manifest.json').read_text())", '_recorded_manifest')
                    # Drop audition only; retain the physical validation and plotting calculations.
                    tree33 = ast.parse(cell_code)
                    for branch in ast.walk(tree33):
                        if isinstance(branch, ast.If):
                            branch.body = [node for node in branch.body if not (isinstance(node, ast.For) and isinstance(node.target, ast.Tuple) and any(isinstance(v, ast.Name) and v.id == 'source' for v in node.target.elts))]
                    cell_code = ast.unparse(tree33)
                exec(compile(cell_code, f'phase2:cell{idx}', 'exec'), env)
        for k in ['audio_features','usable_features','adjusted_features','grid_trials','alpha_trials','alpha_error_check',
                  'alpha_audio_predictions','parameters','uncertainty_table']:
            private['phase2'][k]=env[k]
        grid=env['grid_trials']; alpha=env['alpha_trials']; features=env['audio_features']
        summary['model']={
            'parameters':env['parameters'].tolist(),'n_grid_ratings':len(grid),'n_alpha_ratings':len(alpha),
            'n_eligible_alpha_clips':len(env['alpha_audio_predictions']),
            'n_failed':int(env['reviews'].status.eq('failed').sum()),
            'n_alpha_lt2_peaks':int((features.kind.eq('alpha')&features.n_peaks.lt(2)).sum()),
            'rmse_cv':float(np.sqrt(np.mean(grid.residual**2))),
            'rmse_zero':float(np.sqrt(np.mean(grid.observed**2))),
            'grid_error_quantiles':grid.residual.quantile([.025,.975]).tolist(),
            'alpha_outside_grid_error':int(env['alpha_error_check'].outside_global_band.sum()),
            'alpha_outside_local_error':int(env['alpha_error_check'].outside_local_band.sum()),
            'H2H_MAE_ms':float((features.loc[features.kind.eq('grid'),'h2h_ms']-features.loc[features.kind.eq('grid'),'h2h_known']).abs().mean()),
            'intensity_feature':env['INTENSITY_FEATURE'],
            'model_grid_version':env['MODEL_GRID_VERSION'],
            'rebuilt_PK_MAE':float(env['rebuilt_features'].PK_error.abs().mean()),
            'rebuilt_H2H_MAE_ms':float(env['rebuilt_features'].H2H_error.abs().mean()),
            'n_grid_participants':int(grid.participant.nunique()),
            'n_alpha_unique_clips':int(alpha.path.nunique()),
            'bootstrap':env['uncertainty_table'].to_dict('index'),
            'source_residuals':alpha.groupby('source').apply(lambda g:pd.Series({'n':len(g),'mean_residual':g.residual.mean(),'rho':g.alpha.rank().corr(g.residual.rank())})).to_dict('index'),
        }
        env['uncertainty_table'].to_csv(OUT/'tables'/'phase2_residual_bootstrap.csv')
    print(f'Collected phase {phase}: {len(main)} trials, {len(env["cohort"])} participants',flush=True)
with open(str(_WORK / 'subjective_evidence.pkl'),'wb') as f:pickle.dump(private,f)
(OUT/'tables'/'evidence_summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
print(json.dumps(summary,indent=2,default=str))
