"""Exploratory, read-only screening of completed Phase 2 sessions.
Flags are prompts for human review, never diagnoses, exclusions or pay decisions.
"""
from pathlib import Path
import sqlite3,json
from collections import Counter
import numpy as np
import pandas as pd

DEFAULT_THRESHOLDS=dict(min_main_pairs=30,low_slider_sd=3.,central_90_range=10.,modal_share=.80,
    repeated_pair_share=.60,equal_pair_share=.90,longest_identical_run=20,
    repeat_rating_change=25.,repeat_shift_change=35.,practice_low_sd=3.,
    practice_min_peer_participants=5,practice_min_comparable_pairs=3,
    practice_peer_shift_mae=30.,practice_peer_robust_floor=10.)

def _number(v):
    try:return float(v) if v is not None and np.isfinite(float(v)) else np.nan
    except (TypeError,ValueError):return np.nan

def _spread(values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return dict(n=0,sd=np.nan,variance=np.nan,distinct=0,mode=np.nan,modal_share=np.nan,central_90_range=np.nan)
    counts=Counter(a);mode,count=counts.most_common(1)[0]
    return dict(n=len(a),sd=float(np.std(a,ddof=1)) if len(a)>1 else np.nan,
        variance=float(np.var(a,ddof=1)) if len(a)>1 else np.nan,
        distinct=len(counts),mode=float(mode),modal_share=count/len(a),
        central_90_range=float(np.quantile(a,.95)-np.quantile(a,.05)))

def _longest_run(pairs):
    previous=None;run=best=0
    for a,b in pairs:
        if not (np.isfinite(a) and np.isfinite(b)):previous=None;run=0;continue
        pair=(a,b);run=run+1 if pair==previous else 1;previous=pair;best=max(best,run)
    return best


def review_phase2(database, progress, known_internal_ids=(), thresholds=None):
    limits=dict(DEFAULT_THRESHOLDS);limits.update(thresholds or {})
    completed=progress.loc[progress.status.eq('Finished') & ~progress.prolific_id.isin(known_internal_ids)].copy()
    selected=set(completed.prolific_id);records=[]
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row;db.execute('BEGIN')
        for row in db.execute("SELECT prolific_id,trial_key,trial_index,section,payload FROM trial_data WHERE phase='phase2' ORDER BY id"):
            if row['prolific_id'] not in selected or row['section'] not in ('test','training','attention','consistency'):continue
            d=json.loads(row['payload']);a,b=_number(d.get('Emotion_A')),_number(d.get('Emotion_B'))
            path_a=(d.get('soundA') or {}).get('audioPath');path_b=(d.get('soundB') or {}).get('audioPath')
            role_a=d.get('sound_A_role');role_b=d.get('sound_B_role')
            ref=a if role_a=='reference' else b if role_b=='reference' else np.nan
            target=a if role_a=='transformed' else b if role_b=='transformed' else np.nan
            records.append(dict(prolific_id=row['prolific_id'],key=row['trial_key'],section=row['section'],
                trial_index=d.get('trialIndex',row['trial_index']),A=a,B=b,reference=ref,target=target,
                shift=target-ref,path_A=path_a,path_B=path_b,
                heard_A=d.get('heard_sound_A'),heard_B=d.get('heard_sound_B'),
                repeat_of=d.get('repeatOfTrialKey'),correct=d.get('correct'),
                playback_errors=_number(d.get('playback_errors')),questionnaire=d.get('questionnaire_version'),
                answer_s=_number(d.get('screen_duration_ms',d.get('rt')))/1000))
    raw=pd.DataFrame(records)
    if raw.empty:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    practice=[]
    for r in raw.loc[raw.section.eq('training')].itertuples():
        paths=sorted([p for p in (r.path_A,r.path_B) if p])
        complete=len(paths)==2 and paths[0]!=paths[1] and np.isfinite(r.A) and np.isfinite(r.B)
        by_path={r.path_A:r.A,r.path_B:r.B}
        practice.append(dict(prolific_id=r.prolific_id,practice_number=int(r.trial_index)+1,
            A=r.A,B=r.B,heard_A=r.heard_A,heard_B=r.heard_B,
            pair=(r.questionnaire,tuple(paths)) if complete else None,
            canonical_shift=by_path[paths[1]]-by_path[paths[0]] if complete else np.nan,
            peer_median_shift=np.nan,peer_count=0,absolute_shift_deviation=np.nan,robust_deviation=np.nan))
    practice=pd.DataFrame(practice)
    for i,row in practice.iterrows():
        if row['pair'] is None:continue
        peers=practice.loc[practice.prolific_id.ne(row.prolific_id) & practice['pair'].map(lambda p:p==row['pair'])].dropna(subset=['canonical_shift'])
        # One contribution per other participant and exact unordered asset pair.
        values=peers.groupby('prolific_id').canonical_shift.mean().to_numpy()
        practice.loc[i,'peer_count']=len(values)
        if len(values)<limits['practice_min_peer_participants']:continue
        median=float(np.median(values));mad=float(np.median(np.abs(values-median)))
        error=abs(row.canonical_shift-median)
        practice.loc[i,['peer_median_shift','absolute_shift_deviation','robust_deviation']]=[
            median,error,error/max(1.4826*mad,limits['practice_peer_robust_floor'])]
    repeats=[];rows=[]
    for person in completed.itertuples():
        pid=person.prolific_id;part=raw.loc[raw.prolific_id.eq(pid)]
        main=part.loc[part.section.eq('test')].sort_values('trial_index')
        paired=main.dropna(subset=['A','B']);a=_spread(main.A);b=_spread(main.B)
        pair_counts=Counter(zip(paired.A,paired.B));dominant,count=pair_counts.most_common(1)[0] if pair_counts else ((np.nan,np.nan),0)
        equal=float(paired.A.eq(paired.B).mean()) if len(paired) else np.nan
        longest=_longest_run(zip(main.A,main.B))
        checks=part.loc[part.section.eq('attention')];failed=int(checks.correct.eq(False).sum());correct=int(checks.correct.eq(True).sum())
        playback_errors=int(checks.playback_errors.fillna(0).sum())
        repeat_values=[];shift_values=[];audibility_changes=0;unmatched=0
        for repeat in part.loc[part.section.eq('consistency')].itertuples():
            original=main.loc[main.key.eq(repeat.repeat_of)]
            if len(original)!=1:unmatched+=1;continue
            original=original.iloc[0]
            old={original.path_A:original.A,original.path_B:original.B};new={repeat.path_A:repeat.A,repeat.path_B:repeat.B}
            comparable=set(old)==set(new) and None not in old
            diffs=[abs(old[p]-new[p]) for p in old if comparable and np.isfinite(old[p]) and np.isfinite(new[p])]
            max_change=max(diffs) if len(diffs)==2 else np.nan
            shift_change=abs(repeat.shift-original['shift']) if comparable else np.nan
            if np.isfinite(max_change):repeat_values.append(max_change)
            if np.isfinite(shift_change):shift_values.append(shift_change)
            old_heard={original.path_A:original.heard_A,original.path_B:original.heard_B}
            new_heard={repeat.path_A:repeat.heard_A,repeat.path_B:repeat.heard_B}
            changed=sum(old_heard[p]!=new_heard[p] for p in old_heard if comparable and old_heard[p] is not None and new_heard[p] is not None)
            audibility_changes+=changed
            repeats.append(dict(prolific_id=pid,user_id=person.user_id,repeated_trial=repeat.repeat_of,
                assets_match=comparable,first_A=original.A,first_B=original.B,repeat_A=repeat.A,repeat_B=repeat.B,
                first_reference=original.reference,first_target=original.target,
                repeat_reference=repeat.reference,repeat_target=repeat.target,
                max_asset_rating_change=max_change,emotion_shift_change=shift_change,audibility_changes=changed))
        repeat_max=max(repeat_values) if repeat_values else np.nan
        shift_max=max(shift_values) if shift_values else np.nan
        training=practice.loc[practice.prolific_id.eq(pid)]
        train_spread=_spread(training[['A','B']].to_numpy().ravel())
        peer_matched=training.dropna(subset=['absolute_shift_deviation'])
        train_mae=peer_matched.absolute_shift_deviation.mean()
        reasons=[];domains=set();data_notes=[]
        def flag(domain,text):domains.add(domain);reasons.append(text)
        if failed:flag('attention',f'{failed}/{len(checks)} failed attention checks (audio errors recorded: {playback_errors})')
        if np.isfinite(repeat_max) and repeat_max>=limits['repeat_rating_change']:
            flag('repeat',f'repeated sound rating changed by up to {repeat_max:.0f}/100')
        if np.isfinite(shift_max) and shift_max>=limits['repeat_shift_change']:
            flag('repeat',f'repeated pair emotion difference changed by {shift_max:.0f} points')
        if audibility_changes:flag('repeat',f'{audibility_changes} repeated-sound audibility answers changed')
        if len(paired)>=limits['min_main_pairs']:
            if a['sd']<=limits['low_slider_sd'] or b['sd']<=limits['low_slider_sd']:
                flag('response_pattern',f'low main slider SD: A={a["sd"]:.1f}, B={b["sd"]:.1f}')
            if min(a['central_90_range'],b['central_90_range'])<=limits['central_90_range']:
                flag('response_pattern',f'central 90% of main answers spans only A={a["central_90_range"]:.1f}, B={b["central_90_range"]:.1f} points')
            if max(a['modal_share'],b['modal_share'])>=limits['modal_share']:
                flag('response_pattern',f'most-used slider value accounts for {100*max(a["modal_share"],b["modal_share"]):.0f}% of answers')
            if count/len(paired)>=limits['repeated_pair_share']:
                flag('response_pattern',f'exact A/B pair {dominant} repeated on {100*count/len(paired):.0f}% of rated trials')
            if equal>=limits['equal_pair_share']:
                flag('response_pattern',f'A equals B on {100*equal:.0f}% of rated trials')
            if longest>=limits['longest_identical_run']:
                flag('response_pattern',f'{longest} consecutive trials used the same A/B pair')
        if train_spread['n']>=6 and train_spread['sd']<=limits['practice_low_sd']:
            flag('practice',f'low practice variability: SD={train_spread["sd"]:.1f} over {train_spread["n"]} ratings')
        if len(peer_matched)>=limits['practice_min_comparable_pairs'] and train_mae>=limits['practice_peer_shift_mae']:
            flag('practice',f'practice pair differences depart from leave-one-out peer medians by {train_mae:.1f} points on average')
        if len(checks)<5:data_notes.append(f'only {len(checks)}/5 saved attention checks')
        if not repeat_values:data_notes.append('no comparable repeated-pair sliders')
        if unmatched:data_notes.append('repeat link not found')
        if len(training)<3:data_notes.append(f'only {len(training)}/3 saved practice pairs')
        priority=('Investigate first' if failed>=2 or len(domains)>=2 else 'Review' if domains else 'No screening flags')
        rows.append(dict(prolific_id=pid,user_id=person.user_id,screening=priority,
            flag_domains=len(domains),flag_count=len(reasons),review_reasons='; '.join(reasons) or 'None',
            attention_correct=correct,attention_total=len(checks),attention_failed=failed,
            attention_playback_errors=playback_errors,comparable_repeats=len(repeat_values),
            repeat_max_rating_change=repeat_max,repeat_emotion_shift_change=shift_max,
            main_rated_pairs=len(paired),main_sd_A=a['sd'],main_sd_B=b['sd'],
            main_variance_A=a['variance'],main_variance_B=b['variance'],
            main_central_90_range_A=a['central_90_range'],main_central_90_range_B=b['central_90_range'],
            main_distinct_A=a['distinct'],main_distinct_B=b['distinct'],
            main_mode_A=a['mode'],main_mode_B=b['mode'],
            main_modal_share_A=a['modal_share'],main_modal_share_B=b['modal_share'],
            main_dominant_pair_share=count/len(paired) if len(paired) else np.nan,
            main_equal_AB_share=equal,longest_identical_pair_run=longest,
            practice_rating_count=train_spread['n'],practice_sd=train_spread['sd'],
            practice_variance=train_spread['variance'],practice_distinct=train_spread['distinct'],
            practice_peer_pairs=len(peer_matched),practice_peer_shift_mae=train_mae,
            median_answer_screen_s=person.answer_screen_median_s,
            elapsed_min=person.elapsed_min,estimated_study_min=person.estimated_study_min,
            server_wait_min=person.technical_wait_min,unrecorded_gap_min=person.unrecorded_gap_min,
            grid_version=person.grid_version,data_notes='; '.join(data_notes) or 'None'))
    summary=pd.DataFrame(rows)
    if not summary.empty:
        summary['_priority']=summary.screening.map({'Investigate first':0,'Review':1,'No screening flags':2})
        summary=summary.sort_values(['_priority','flag_domains','flag_count','user_id'],ascending=[True,False,False,True]).drop(columns='_priority').reset_index(drop=True)
    # Exact file-pair keys are used internally; show concise practice numbers instead.
    practice=practice.drop(columns='pair').merge(completed[['prolific_id','user_id']],on='prolific_id',how='left')
    threshold_table=pd.DataFrame([dict(rule=k,value=v) for k,v in limits.items()])
    return summary,pd.DataFrame(repeats),practice,threshold_table


def phase2_main_ratings(database, prolific_ids):
    """Main responses only, with A/B resolved into reference/target roles."""
    selected=set(prolific_ids);rows=[]
    names={'diverse':'Plugin','shared':'Plugin grid centers','baseline':'Turchet',
           'youtube':'YouTube separated','youtube_background':'YouTube with residual',
           'isolated':'YouTube separated','background':'YouTube with residual'}
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True) as db:
        for pid,key,payload in db.execute("SELECT prolific_id,trial_key,payload FROM trial_data WHERE phase='phase2' AND section='test' ORDER BY id"):
            if pid not in selected:continue
            d=json.loads(payload);a,b=_number(d.get('Emotion_A')),_number(d.get('Emotion_B'))
            role_a=d.get('sound_A_role');role_b=d.get('sound_B_role')
            reference=a if role_a=='reference' else b if role_b=='reference' else np.nan
            target=a if role_a=='transformed' else b if role_b=='transformed' else np.nan
            rows.append(dict(prolific_id=pid,trial_key=key,alpha=_number(d.get('alpha')),
                category=names.get(d.get('condition'),d.get('condition','Unknown')),
                Original=reference,Edit=target,emotion_shift=target-reference))
    return pd.DataFrame(rows,columns=['prolific_id','trial_key','alpha','category','Original','Edit','emotion_shift'])
