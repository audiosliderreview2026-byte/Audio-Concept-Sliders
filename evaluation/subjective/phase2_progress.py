"""Read-only Phase 2 progress and timing summaries, including unfinished sessions.

Wall time is observed elapsed time. Active time is an explicitly labelled
estimate: hidden-tab time, break screens and server-permission waits are omitted;
long interaction-free intervals are capped at an adjustable threshold. It cannot
identify every technical outage or distinguish quiet reading from inactivity.
"""
from pathlib import Path
import json
import sqlite3
from collections import defaultdict
import numpy as np
import pandas as pd

EXPECTED_MAIN = 190

def _date(value):
    return pd.to_datetime(value, utc=True, errors='coerce') if value else pd.NaT


def _union_seconds(intervals):
    intervals=sorted((a,b) for a,b in intervals if pd.notna(a) and pd.notna(b) and b>=a)
    if not intervals:return 0.
    start,end=intervals[0];total=0.
    for a,b in intervals[1:]:
        if a>end:total+=(end-start).total_seconds();start,end=a,b
        else:end=max(end,b)
    return total+(end-start).total_seconds()


def phase2_progress(database, idle_threshold_seconds=120):
    """Return participant table, deduplicated screen table and source metadata.

    Screen UUIDs collapse checkpoint/final/event/answer duplicates. The longest
    observation per screen wins. No table or assignment is modified.
    """
    database=Path(database).resolve()
    if not database.is_file():raise FileNotFoundError(database)
    if idle_threshold_seconds<=0:raise ValueError('Idle threshold must be positive')
    screens={};stats=defaultdict(lambda:dict(main=set(),feedback=[],attention=0,
        attention_correct=0,practice=0,consistency=0,first=None,last=None,grid=set()))
    def contact(pid,stamp):
        d=stats[pid]
        if stamp:
            d['first']=min(d['first'],stamp) if d['first'] else stamp
            d['last']=max(d['last'],stamp) if d['last'] else stamp
    def timed(pid,payload,stamp):
        t=payload.get('timing') or {};sid=t.get('screen_id')
        if not sid:return
        duration=payload.get('screen_duration_ms')
        if duration is None:return
        duration=max(0.,float(duration))
        visible=t.get('visible_duration_ms')
        visible=max(0.,min(duration,float(visible))) if visible is not None else duration
        points=[0.,duration]
        for event in t.get('interactions') or []:
            at=event.get('at_ms')
            if at is not None and np.isfinite(at):points.append(max(0.,min(duration,float(at))))
        gaps=np.diff(sorted(set(points)))
        bounded=float(np.minimum(gaps,idle_threshold_seconds*1000).sum())
        step=payload.get('step') or 'instruction'
        label=t.get('screen_label') or ''
        kind=('break' if label.strip().lower()=='time for a break' else
              'server_wait' if step=='server_permission' else 'task')
        record=dict(prolific_id=pid,screen_id=sid,step=step,label=label,kind=kind,
            duration_s=duration/1000,visible_s=visible/1000,hidden_s=(duration-visible)/1000,
            estimated_active_s=min(visible,bounded)/1000,
            training=bool(payload.get('training')),trial_index=payload.get('trialIndex',payload.get('trial_index')),
            complete=bool(payload.get('timing_complete')),started_at=t.get('started_at'),
            measured_at=t.get('measured_at'),received_at=stamp)
        key=(pid,sid);old=screens.get(key)
        if old is None or (record['duration_s'],record['complete'])>(old['duration_s'],old['complete']):screens[key]=record
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        # A consistent read transaction across the tables.
        db.execute('BEGIN')
        assigned=pd.read_sql_query("SELECT * FROM phase_assignments WHERE phase='phase2'",db)
        for row in db.execute("SELECT prolific_id,created_at,payload FROM trial_data WHERE phase='phase2' ORDER BY id"):
            pid=row['prolific_id'];d=json.loads(row['payload']);contact(pid,row['created_at']);timed(pid,d,row['created_at'])
        for row in db.execute("SELECT prolific_id,trial_key,section,created_at,payload FROM trial_data WHERE phase='phase2' ORDER BY id"):
            pid=row['prolific_id'];d=stats[pid];section=row['section']
            if section=='test':d['main'].add(row['trial_key'])
            elif section=='feedback':d['feedback'].append(row['created_at'])
            elif section=='training':d['practice']+=1
            elif section=='consistency':d['consistency']+=1
            elif section=='attention':
                d['attention']+=1;d['attention_correct']+=json.loads(row['payload']).get('correct') is True
        for row in db.execute("SELECT prolific_id,created_at,payload FROM research_events WHERE phase='phase2' ORDER BY created_at,event_id"):
            contact(row['prolific_id'],row['created_at']);timed(row['prolific_id'],json.loads(row['payload']),row['created_at'])
        def paths(value):
            if isinstance(value,dict):
                for k,v in value.items():
                    if k=='audioPath' and isinstance(v,str):yield v
                    else:yield from paths(v)
            elif isinstance(value,list):
                for v in value:yield from paths(v)
        for row in db.execute("SELECT prolific_id,units FROM study_controls WHERE phase='phase2'"):
            for url in paths(json.loads(row['units'])):
                if '/segments_5s/Turchet_baseline' in url:
                    stats[row['prolific_id']]['grid'].add(url.split('/segments_5s/')[1].split('/')[0])
    sf=pd.DataFrame(list(screens.values()))
    if not sf.empty:
        for col in ['started_at','measured_at','received_at']:sf[col]=pd.to_datetime(sf[col],utc=True,errors='coerce')
    rows=[]
    for assignment in assigned.to_dict('records'):
        pid=assignment['prolific_id'];d=stats[pid];n=len(d['main'])
        finished=n>=EXPECTED_MAIN and bool(d['feedback'])
        end=_date(min(d['feedback'])) if finished else _date(d['last'])
        first_server=_date(d['first'])
        ss=sf.loc[sf.prolific_id.eq(pid)].copy() if not sf.empty else sf.copy()
        if not ss.empty:
            # Discard later retest/return events after a saved final feedback.
            ss=ss.loc[ss.received_at.le(end+pd.Timedelta(seconds=2))]
            # Large client/server clock differences make absolute timing unsafe.
            skew=(ss.received_at-ss.measured_at).dt.total_seconds()
            ss['clock_suspect']=skew.abs().gt(300)
            good=ss.loc[~ss.clock_suspect]
            start=min(first_server,good.started_at.min()) if len(good) and pd.notna(good.started_at.min()) else first_server
            actual_end=max(end,good.measured_at.max()) if len(good) and pd.notna(good.measured_at.max()) else end
            wall=max(0.,(actual_end-start).total_seconds()) if pd.notna(start) and pd.notna(actual_end) else np.nan
            task=ss.loc[ss.kind.eq('task')];breaks=ss.loc[ss.kind.eq('break')];wait=ss.loc[ss.kind.eq('server_wait')]
            intervals=list(zip(good.started_at,good.measured_at));covered=_union_seconds(intervals)
            overlap=max(0.,sum(max(0.,(b-a).total_seconds()) for a,b in intervals if pd.notna(a) and pd.notna(b))-covered)
            active=min(wall,task.estimated_active_s.sum()) if pd.notna(wall) else task.estimated_active_s.sum()
            visible=min(wall,task.visible_s.sum()) if pd.notna(wall) else task.visible_s.sum()
            answers=task.loc[task.step.eq('ratings') & ~task.training,'visible_s']
            numbers=dict(elapsed_min=wall/60,recorded_task_visible_min=visible/60,
                estimated_study_min=active/60,break_min=breaks.duration_s.sum()/60,
                technical_wait_min=wait.visible_s.sum()/60,hidden_min=ss.hidden_s.sum()/60,
                idle_adjustment_min=max(0.,visible-active)/60,
                unrecorded_gap_min=max(0.,wall-covered)/60 if pd.notna(wall) and len(good) else np.nan,
                overlapping_screens_min=overlap/60,answer_screen_median_s=answers.median(),
                timed_screens=len(ss),completed_screens=int(ss.complete.sum()),
                suspect_clock_screens=int(ss.clock_suspect.sum()))
        else:
            start=first_server;numbers={k:np.nan for k in ['elapsed_min','recorded_task_visible_min','estimated_study_min','break_min','technical_wait_min','hidden_min','idle_adjustment_min','unrecorded_gap_min','overlapping_screens_min','answer_screen_median_s']}
            numbers.update(timed_screens=0,completed_screens=0,suspect_clock_screens=0)
        status=('Finished' if finished else 'Main complete; feedback pending' if n>=EXPECTED_MAIN else
                'Unfinished' if n else 'No main trials yet' if d['first'] else 'Registered only')
        rows.append(dict(prolific_id=pid,user_id=assignment['user_id'],valid=bool(assignment['valid']),
            status=status,main_completed=n,main_expected=EXPECTED_MAIN,progress_pct=100*n/EXPECTED_MAIN,
            feedback_saved=bool(d['feedback']),practice_completed=d['practice'],
            attention_correct=d['attention_correct'],attention_completed=d['attention'],
            consistency_saved=bool(d['consistency']),grid_version=', '.join(sorted(d['grid'])) or 'not registered',
            first_activity_utc=start,last_activity_utc=_date(d['last']),
            study_end_utc=end if finished else pd.NaT,**numbers))
    result=pd.DataFrame(rows).sort_values(['user_id','first_activity_utc','prolific_id']).reset_index(drop=True)
    asof=max((_date(d['last']) for d in stats.values() if d['last']),default=pd.NaT)
    result['minutes_since_last_contact'] = (asof-pd.to_datetime(result.last_activity_utc,utc=True)).dt.total_seconds().div(60).where(~result.status.eq('Finished'))
    result['minutes_since_first_activity_at_snapshot'] = (asof-pd.to_datetime(result.first_activity_utc,utc=True)).dt.total_seconds().div(60).where(~result.status.eq('Finished'))
    metadata=dict(database=str(database),database_bytes=database.stat().st_size,
        latest_phase2_record_utc=asof,idle_threshold_seconds=idle_threshold_seconds,
        timing_note='Estimated activity, not an exact measure of attention or a labelled outage duration.')
    return result,sf,metadata
