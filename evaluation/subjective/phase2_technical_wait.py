"""Read-only outage triage and proposed GBP bonuses; never submits payments.

An absence of server writes is an inferred incident, not an exact outage log.
Recorded visible permission-screen time is a lower-bound proxy. Supported shared
incident estimates require activity close before and after the interruption.
"""
from pathlib import Path
from collections import defaultdict
from bisect import bisect_left,bisect_right
from decimal import Decimal,ROUND_CEILING
import json,sqlite3
import numpy as np
import pandas as pd

DEFAULTS=dict(hourly_rate_gbp=11.,long_wait_seconds=30.,ordinary_wait_max_seconds=10.,
             incident_min_gap_seconds=300.,incident_max_gap_seconds=14400.,
             incident_context_seconds=300.,incident_min_people=3,
             before_incident_minutes=5.,after_incident_minutes=15.,
             policy='supported_incident')

def _stamp(value):
    if not value:return None
    try:return pd.Timestamp(value,tz='UTC').timestamp()
    except (ValueError,TypeError):
        try:return pd.Timestamp(value).tz_convert('UTC').timestamp()
        except (ValueError,TypeError):return None


def _union_length(intervals):
    intervals=sorted((a,b) for a,b in intervals if b>a)
    if not intervals:return 0.
    start,end=intervals[0];total=0.
    for a,b in intervals[1:]:
        if a>end:total+=end-start;start,end=a,b
        else:end=max(end,b)
    return total+end-start


def _weighted_union(segments):
    """Integrate maximum weight, preventing overlapping browser screens doubling pay."""
    boundaries=sorted({t for a,b,w in segments if b>a for t in (a,b)})
    total=0.
    for a,b in zip(boundaries[:-1],boundaries[1:]):
        weight=max((w for left,right,w in segments if left<b and right>a),default=0.)
        total+=(b-a)*weight
    return total


def _gbp(seconds,rate):
    amount=Decimal(str(max(0.,seconds)))*Decimal(str(rate))/Decimal(3600)
    return float(amount.quantize(Decimal('.01'),rounding=ROUND_CEILING))


def technical_wait_review(database, progress, known_internal_ids=(), settings=None, already_paid=None):
    cfg=dict(DEFAULTS);cfg.update(settings or {});already_paid=already_paid or {}
    if cfg['policy'] not in ('visible_only','supported_incident'):raise ValueError('Unknown bonus policy')
    if cfg['hourly_rate_gbp']<0:raise ValueError('Rate must be nonnegative')
    people=progress.loc[~progress.prolific_id.isin(known_internal_ids)].copy()
    selected=set(people.prolific_id);contacts=defaultdict(set);lags=defaultdict(list);screens={};sessions=defaultdict(set)
    # Finished-session feedback bounds prevent later test/revisit screens being paid.
    cutoffs={r.prolific_id:(_stamp(r.study_end_utc) if r.status=='Finished' else None) for r in people.itertuples()}
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.execute('BEGIN')
        for pid,received,payload in db.execute("SELECT prolific_id,created_at,payload FROM research_events WHERE phase='phase2' ORDER BY created_at,event_id"):
            if pid not in selected:continue
            at=_stamp(received);cut=cutoffs.get(pid)
            if at is None or (cut is not None and at>cut+2):continue
            contacts[pid].add(at);d=json.loads(payload);t=d.get('timing') or {}
            if d.get('SESSION_ID'):sessions[pid].add(str(d['SESSION_ID']))
            measured=_stamp(t.get('measured_at'))
            if measured is not None:lags[pid].append(at-measured)
            if d.get('step')!='server_permission' or not t.get('screen_id'):continue
            duration=max(0.,float(d.get('screen_duration_ms') or 0)/1000.)
            visible=max(0.,min(duration,float(t.get('visible_duration_ms',duration*1000))/1000.))
            retries=sum(i.get('control_id')=='permission-retry' and i.get('type')=='click' for i in t.get('interactions',[]))
            record=dict(prolific_id=pid,screen_id=t['screen_id'],duration_s=duration,visible_s=visible,
                hidden_s=duration-visible,retry_clicks=retries,start=_stamp(t.get('started_at')),end=measured,received=at)
            key=(pid,t['screen_id'])
            if key not in screens or duration>screens[key]['duration_s']:screens[key]=record
        for pid,received in db.execute("SELECT prolific_id,created_at FROM trial_data WHERE phase='phase2'"):
            if pid not in selected:continue
            at=_stamp(received);cut=cutoffs.get(pid)
            if at is not None and (cut is None or at<=cut+2):contacts[pid].add(at)
    # Infer write-blackout candidates only within a populated recruitment period.
    ordered=sorted((at,pid) for pid,values in contacts.items() for at in values)
    times=[x[0] for x in ordered];incidents=[]
    for i in range(1,len(ordered)):
        left,right=ordered[i-1][0],ordered[i][0];gap=right-left
        if not cfg['incident_min_gap_seconds']<=gap<=cfg['incident_max_gap_seconds']:continue
        context=cfg['incident_context_seconds']
        before={pid for _,pid in ordered[bisect_left(times,left-context):i]}
        after={pid for _,pid in ordered[i:bisect_right(times,right+context)]}
        if min(len(before),len(after))<cfg['incident_min_people']:continue
        incidents.append(dict(incident_id=len(incidents)+1,start=left,end=right,
            duration_min=gap/60,participants_before=len(before),participants_after=len(after),
            evidence='Shared server-write gap; inferred, not exact outage boundaries'))
    normal=[v['duration_s'] for v in screens.values() if 0<v['duration_s']<=cfg['ordinary_wait_max_seconds']]
    fallback=float(np.median(normal)) if normal else 1.
    by_person=defaultdict(list)
    for record in screens.values():by_person[record['prolific_id']].append(record)
    rows=[];details=[]
    for person in people.itertuples():
        pid=person.prolific_id;observed=by_person[pid];history=sorted(contacts[pid])
        ordinary=[r['duration_s'] for r in observed if 0<r['duration_s']<=cfg['ordinary_wait_max_seconds']]
        baseline=float(np.median(ordinary)) if len(ordinary)>=10 else fallback
        # Lower quantile estimates device clock offset from promptly delivered events;
        # delayed uploads shift the opposite tail. Absolute timing remains approximate.
        offset=float(np.quantile(lags[pid],.1)) if len(lags[pid])>=10 else 0.
        reliable_clock=len(lags[pid])>=10
        long=[r for r in observed if r['duration_s']>=cfg['long_wait_seconds']]
        segments=[];hidden=0.;retries=0
        for r in long:
            start=(r['start']+offset) if r['start'] is not None and reliable_clock else r['received']-r['duration_s']
            end=start+r['duration_s'];span=max(0.,r['duration_s']-baseline)
            excess=max(0.,r['visible_s']-baseline)
            if span:segments.append((start+baseline,end,excess/span))
            hidden+=r['hidden_s'];retries+=r['retry_clicks']
            details.append(dict(prolific_id=pid,user_id=person.user_id,evidence='Recorded permission screen',
                start_utc=pd.to_datetime(start,unit='s',utc=True),end_utc=pd.to_datetime(end,unit='s',utc=True),
                recorded_min=r['duration_s']/60,visible_excess_min=excess/60,
                hidden_min=r['hidden_s']/60,retry_clicks=r['retry_clicks'],automatically_included=True))
        confirmed=_weighted_union(segments)
        supported=[];possible=[];unsupported=False
        for incident in incidents:
            a,b=incident['start'],incident['end'];index=bisect_right(history,a)-1
            if index<0 or a-history[index]>cfg['before_incident_minutes']*60:continue
            next_index=bisect_left(history,b);after=history[next_index] if next_index<len(history) else None
            potential=(a,b);possible.append(potential)
            supported_flag=after is not None and after-b<=cfg['after_incident_minutes']*60
            if supported_flag:supported.append(potential)
            else:unsupported=True
            details.append(dict(prolific_id=pid,user_id=person.user_id,
                evidence='Probable shared interruption' if supported_flag else 'Possible interruption; return not close enough',
                start_utc=pd.to_datetime(a,unit='s',utc=True),end_utc=pd.to_datetime(b,unit='s',utc=True),
                recorded_min=(b-a)/60,visible_excess_min=np.nan,hidden_min=np.nan,retry_clicks=np.nan,
                automatically_included=supported_flag and cfg['policy']=='supported_incident'))
        inferred=_union_length(supported);potential=_union_length(possible)
        used=supported if cfg['policy']=='supported_incident' else []
        # Weight one for a supported outage, observed visibility weight for other
        # recorded waits: a conservative non-overlapping union, never two payments
        # for the same wall-clock minute.
        paid_seconds=_weighted_union(segments+[(a,b,1.) for a,b in used])
        conservative=_gbp(paid_seconds,cfg['hourly_rate_gbp']);paid=float(already_paid.get(pid,0))
        # An unresolved incident gap is not evidence of zero waiting. Leave the
        # final proposal blank, while exposing the evidence-based floor and the
        # incident-inclusive estimate for review.
        proposed=np.nan if unsupported else conservative
        remaining=max(0.,round(proposed-paid,2)) if np.isfinite(proposed) else np.nan
        incident_inclusive=_weighted_union(segments+[(a,b,1.) for a,b in possible])
        uncertain=unsupported or hidden>60 or (long and not reliable_clock)
        classification=('Likely affected; some waiting needs review' if uncertain else
                        'Supported shared interruption' if inferred else
                        'Recorded prolonged server wait' if confirmed else 'No captured evidence')
        notes=[]
        if unsupported:notes.append('No prompt return after shared gap; extra waiting not auto-paid')
        if hidden>60:notes.append('Hidden-tab waiting excluded from recorded lower bound; may merit additional compensation')
        if long and not reliable_clock:notes.append('Too few samples to align device clock reliably')
        if not confirmed and not potential:notes.append('No captured evidence does not establish that no problem occurred')
        rows.append(dict(prolific_id=pid,user_id=person.user_id,completion_status=person.status,
            technical_issue_evidence=classification,recorded_visible_wait_min=confirmed/60,
            supported_shared_gap_min=inferred/60,possible_shared_gap_min=potential/60,
            estimated_compensable_wait_min=paid_seconds/60,excluded_hidden_wait_min=hidden/60,
            ordinary_wait_baseline_s=baseline,prolonged_wait_screens=len(long),retry_clicks=retries,
            manual_review=bool(uncertain),conservative_estimate_gbp=conservative,
            recorded_only_bonus_gbp=_gbp(confirmed,cfg['hourly_rate_gbp']),
            incident_inclusive_estimate_gbp=_gbp(incident_inclusive,cfg['hourly_rate_gbp']),
            suggested_bonus_gbp=proposed,already_paid_gbp=paid,
            remaining_bonus_gbp=remaining,notes='; '.join(notes),
            session_ids_recorded='; '.join(sorted(sessions[pid])),bonus_policy=cfg['policy']))
    summary=pd.DataFrame(rows).sort_values(['manual_review','estimated_compensable_wait_min','user_id'],ascending=[False,False,True]).reset_index(drop=True)
    incident_frame=pd.DataFrame([{**{k:v for k,v in r.items() if k not in ('start','end')},
        'start_utc':pd.to_datetime(r['start'],unit='s',utc=True),
        'end_utc':pd.to_datetime(r['end'],unit='s',utc=True)} for r in incidents])
    return summary,pd.DataFrame(details),incident_frame,pd.DataFrame([{'setting':k,'value':v} for k,v in cfg.items()])
