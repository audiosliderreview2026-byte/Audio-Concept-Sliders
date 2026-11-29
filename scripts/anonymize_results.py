"""Export an analysis-only SQLite snapshot. Never publish the source or key file.

Usage: python scripts/anonymize_results.py SOURCE DEST --key-file PRIVATE_KEY
The output cannot be used as the live app database. Use a new destination.
"""
import argparse
import datetime as dt
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import sqlite3

# These fields are unnecessary for ratings/timing analysis and may identify people.
DROP = {'STUDY_ID','SESSION_ID','study_id','session_id','prolificID','prolific_id',
        'participantId','participant_id','general_feedback','volume_change_reason',
        'volume_explanation','volume_changed','stimulus','token','session_token',
        'ticket','audio_token','request_hash','request_id','screen_id','invalid_reason',
        'detail','ip','ip_address','user_agent','url','href','referrer','page_url'}
TABLES = {
 'participants': ['prolific_id','created_at','last_seen_at','user_id'],
 'phase_assignments': ['prolific_id','phase','user_id','valid','created_at','invalidated_at','shared_slot'],
 'trial_data': ['id','prolific_id','phase','trial_key','trial_index','section','sound_id','training','payload','created_at'],
 'research_events': ['event_id','prolific_id','user_id','phase','section','trial_index','client_time','payload','stimuli','created_at'],
 'integrity_flags': ['id','prolific_id','phase','code','trial_key','severity','created_at'],
}

def export(source, destination, key_file, internal_ids=()):
 source, destination, key_file = map(Path, (source,destination,key_file))
 if destination.exists(): raise FileExistsError(destination)
 if not key_file.exists():
  key_file.parent.mkdir(parents=True,exist_ok=True)
  key_file.write_bytes(secrets.token_bytes(32)); key_file.chmod(0o600)
 key=key_file.read_bytes()
 def pseudonym(value):
  return 'participant_'+hmac.new(key,str(value).encode(),hashlib.sha256).hexdigest()[:16]
 def parse(value):
  try:return dt.datetime.fromisoformat(str(value).replace('Z','+00:00')).replace(tzinfo=None)
  except (ValueError,TypeError):return None
 src=sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True);src.row_factory=sqlite3.Row
 ids=[r[0] for r in src.execute('SELECT prolific_id FROM participants')]
 aliases={pid:pseudonym(pid) for pid in ids}
 long_ids=[pid for pid in ids if len(pid)>=12]
 identity_pattern=re.compile('|'.join(re.escape(pid) for pid in sorted(long_ids,key=len,reverse=True))) if long_ids else None
 anchors={}
 for pid in ids:
  dates=[parse(r[0]) for r in src.execute('SELECT created_at FROM trial_data WHERE prolific_id=?',(pid,))]
  first=min([x for x in dates if x] or [dt.datetime(2000,1,1)])
  anchors[pid]=first-dt.datetime(2000,1,1)
 def text(value,pid):
  if value in aliases and not value.isdecimal():return aliases[value]
  if identity_pattern:value=identity_pattern.sub(lambda match:aliases[match.group(0)],value)
  if re.fullmatch(r'\d{4}-\d\d-\d\d[T ][\d:]+(?:\.\d+)?(?:Z|\+00:00)?',value):
   date=parse(value)
   if date:return (date-anchors[pid]).isoformat(timespec='milliseconds')+'Z'
  # Browser identifiers are not needed; retain grouping through keyed hashes.
  if re.fullmatch(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}',value,re.I):
   return hmac.new(key,value.encode(),hashlib.sha256).hexdigest()[:24]
  if value.startswith(('http://','https://')):return None
  return value
 def clean(obj,pid):
  if isinstance(obj,dict):
   out={k:clean(v,pid) for k,v in obj.items() if k not in DROP and not re.search('feedback|password|secret|authorization|fingerprint',k,re.I)}
   # Needed for deduplicating timing checkpoints, but never retain the browser UUID.
   if obj.get('screen_id'):out['screen_id']=hmac.new(key,str(obj['screen_id']).encode(),hashlib.sha256).hexdigest()[:24]
   return out
  if isinstance(obj,list):return [clean(v,pid) for v in obj]
  if isinstance(obj,str):return text(obj,pid)
  return obj
 destination.parent.mkdir(parents=True,exist_ok=True)
 dst=sqlite3.connect(destination)
 counts={}
 for table,requested in TABLES.items():
  schema={r['name']:r['type'] for r in src.execute('PRAGMA table_info('+table+')')}
  cols=[x for x in requested if x in schema]
  extra=', is_internal_test INTEGER' if table=='participants' else ''
  dst.execute('CREATE TABLE '+table+' ('+', '.join('"'+x+'" '+schema[x] for x in cols)+extra+')')
  n=0
  for row in src.execute('SELECT '+','.join('"'+x+'"' for x in cols)+' FROM '+table):
   record=dict(row);pid=record['prolific_id']; payload=json.loads(record.get('payload') or '{}')
   if (record.get('section')=='feedback' or 'feedback' in str(payload.get('step','')).lower()
       or any(x in payload for x in ['general_feedback','volume_change_reason','volume_explanation'])):continue
   if table=='research_events' and payload.get('step')=='participant_context':continue
   for field,value in list(record.items()):
    if field=='prolific_id':record[field]=pseudonym(pid)
    elif field=='event_id':record[field]=hmac.new(key,str(value).encode(),hashlib.sha256).hexdigest()[:24]
    elif field=='stimuli':record[field]=json.dumps(clean(json.loads(value),pid)) if value else value
    elif field=='payload':record[field]=json.dumps(clean(payload,pid),separators=(',',':'),ensure_ascii=False)
    elif isinstance(value,str):record[field]=text(value,pid)
   if table=='participants':record['is_internal_test']=int(pid in internal_ids)
   dst.execute('INSERT INTO '+table+' VALUES ('+','.join('?' for _ in record)+')',list(record.values()));n+=1
  counts[table]=n;dst.commit();print(table, n, 'rows exported', flush=True)
 for table in ['trial_data','research_events','phase_assignments']:
  dst.execute('CREATE INDEX idx_'+table+'_participant ON '+table+'(prolific_id,phase)')
 dst.commit();assert dst.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
 dst.close();src.close()
 return counts

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('destination');p.add_argument('--key-file',required=True)
 p.add_argument('--internal-id',action='append',default=[],help='Private test account to mark for exclusion; repeat as needed')
 a=p.parse_args();print(json.dumps(export(a.source,a.destination,a.key_file,a.internal_id),indent=2))
