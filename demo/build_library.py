"""Build the lossless browsable library. No participant-level data is exported.
Requires app_audio, training_audio and the prepared de-identified snapshot.
"""
from pathlib import Path
import argparse,sqlite3,json,re,hashlib,collections,concurrent.futures
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audio-root',type=Path,default=ROOT/'app');p.add_argument('--training-root',type=Path,default=ROOT/'data/training/prompt_edits');p.add_argument('--neutral-root',type=Path,default=ROOT/'data/training/neutral');a=p.parse_args()
OUT=ROOT/'demo';MEDIA=OUT/'library-audio';MEDIA.mkdir(exist_ok=True)
def canonical(path):return path.replace('/rms_matched_v1/','/')
def family(path):
 if 'Turchet_baseline' in path:return 'Turchet'
 if 'turchet_centers' in path:return 'Walker2 shared'
 if 'plugin' in path:return 'Walker2 diverse'
 if 'yt_edit+residual' in path or 'test_yt_originals/' in path:return 'Youtube with background'
 return 'Youtube isolated'
def source_key(path):
 name=Path(path).stem.split('__')[0]
 if 'turchet_centers' in path or 'Turchet_baseline' in path:return '_'.join(name.split('_')[:2])
 return name

def segment(path):return 'first' if '__first_' in path else 'second'
def label(source):
 if source.startswith('dress_shoes'):return 'Dress shoes'+(' · take '+source.split('_')[-1] if source.split('_')[-1].isdigit() else '')
 if source.startswith(('dress_','sneakers_')):
  words=source.split('_');return ('Dress shoes' if words[0]=='dress' else 'Sneakers')+' · '+words[1]+(' · '+words[-1] if len(words)>2 and words[-1].isdigit() else '')
 return re.sub(r'_chunk_(\d+)',r' · excerpt \1',source).replace('_',' ').capitalize()
# Aggregate the same completed cohorts as the primary notebooks; exclude training/checks/repeats.
c=sqlite3.connect((ROOT/'data/subjective/results_anonymized.sqlite').as_uri()+'?mode=ro',uri=True)
rows=c.execute("""SELECT t.phase,t.prolific_id,t.payload FROM trial_data t JOIN participants p USING(prolific_id)
WHERE t.section='test' AND p.is_internal_test=0 AND (SELECT COUNT(*) FROM trial_data q WHERE q.prolific_id=t.prolific_id AND q.phase=t.phase AND q.section='test')>=CASE t.phase WHEN 'phase1' THEN 234 WHEN 'phase2' THEN 190 ELSE 180 END""")
metrics=collections.defaultdict(lambda:collections.defaultdict(dict));references={};ref_by_source={}
for phase,pid,raw in rows:
 d=json.loads(raw);target=d.get('transformed') or {};ref=d.get('reference') or {};path=target.get('audioPath') or d.get('audioPath')
 if not path:continue
 path=canonical(path)
 if target.get('audioPath') and ref.get('audioPath'):
  references[path]=canonical(ref['audioPath']);ref_by_source[family(path),source_key(path),segment(path)]=canonical(ref['audioPath'])
 def add(key,value):
  if isinstance(value,(int,float)) and np.isfinite(value):metrics[path][key][pid]=float(value)
 if phase=='phase1':
  add('naturalness',d.get('plausibilite'));add('artefacts',d.get('integrite'))
 elif phase=='phase2' and d.get('heard_sound_A') and d.get('heard_sound_B'):
  x,y=d.get('Emotion_A'),d.get('Emotion_B')
  if isinstance(x,(int,float)) and isinstance(y,(int,float)):add('emotion',(y-x) if d.get('sound_A_role')=='reference' else x-y)
 elif phase=='phase3':
  for name,key in [('ground','ground_type'),('walker','walker_identity'),('background','environment')]:add(name,d.get(key))
items=[];jobs=[]
def register(path,kind,source,fam,**extra):
 public='/'+str(path.relative_to(a.audio_root)).replace('\\','/') if path.is_relative_to(a.audio_root) else None
 identity=canonical(public) if public else ('training/edits/'+path.relative_to(a.training_root).as_posix() if path.is_relative_to(a.training_root) else 'training/neutral/'+path.name)
 ident=hashlib.sha256(identity.encode()).hexdigest()[:20]
 scores={k:{'mean':round(float(np.mean(list(v.values()))),3),'n':len(v)} for k,v in metrics.get(canonical(public or ''),{}).items() if v}
 item=dict(id=ident,kind=kind,source=source,title=('Source '+source if kind=='training' else label(source)),family=fam,metrics=scores,**extra)
 if public:item['studyPath']=public
 items.append(item);jobs.append((path,item));return item
r=a.audio_root/'static/stimulis';matched=r/'rms_matched_v1/segments_5s'
for folder in ['test_plugin_edits','test_plugin_turchet_centers_edits','test_yt_edits','yt_edit+residual']:
 for file in sorted((matched/folder).glob('*.wav')):
  m=re.search(r'__alpha_([mp])(\d+)[pd](\d+)',file.name)
  if not m:continue
  alpha=(-1 if m[1]=='m' else 1)*float(m[2]+'.'+m[3])
  if abs(alpha)>12:continue
  path='/'+file.relative_to(a.audio_root).as_posix();register(file,'edits',source_key(path),family(path),alpha=alpha,segment=segment(path))
for folder in ['test_plugin_originals','test_plugin_turchet_centers_edits/originals','test_yt_originals','test_yt_originals_separated']:
 for file in sorted((matched/folder).glob('*.wav')):
  path='/'+file.relative_to(a.audio_root).as_posix();register(file,'originals',source_key(path),family(path),segment=segment(path))
# Training sets are prompt-edited input examples, not learned-slider outputs.
for file in sorted(a.neutral_root.glob('*.wav')):register(file,'training',file.stem,'Training originals',role='neutral',adjective='neutral')
for file in sorted(a.training_root.rglob('*.wav')):
 parts=file.relative_to(a.training_root).parts
 if len(parts)!=3:continue
 pole,adjective,_=parts;source=file.stem[:-len('_'+adjective)] if file.stem.endswith('_'+adjective) else file.stem
 register(file,'training',source,'Training edits',role=pole,adjective=adjective)
grid=r/'segments_5s/Turchet_baseline_pk_rebuilt_v2'
for file in sorted(grid.glob('*.wav')):
 m=re.search(r'__H2H_([\d.]+)ms__PK_([\d.]+)dB',file.name)
 if m:register(file,'turchet',source_key(str(file)),'Turchet',segment=segment(str(file)),h2h=float(m[1]),pk=float(m[2]))
# Add unpaired shared originals referenced by the actual orders, if they are outside the matched folder.
known={canonical(i.get('studyPath','')) for i in items if i['kind']=='originals'}
for ref in sorted(set(references.values())):
 if ref in known or 'Turchet_baseline' in ref:continue
 candidate=a.audio_root/ref.lstrip('/');preferred=r/'rms_matched_v1'/Path(ref).relative_to('/static/stimulis')
 if preferred.exists():candidate=preferred
 if candidate.exists():register(candidate,'originals',source_key(ref),family(ref),segment=segment(ref));known.add(ref)
def encode(job):
 path,item=job;info=sf.info(path)
 if info.subtype not in ('PCM_16','PCM_24'):raise ValueError(f'Unsupported lossless source subtype: {info.subtype}: {path}')
 dest=MEDIA/(item['id']+'.flac')
 legacy=MEDIA/(hashlib.sha256(str(path).encode()).hexdigest()[:20]+'.flac')
 if legacy.exists() and not dest.exists():legacy.rename(dest)
 pcm,rate=sf.read(path,dtype='int32',always_2d=True)
 if not dest.exists():sf.write(dest,pcm,rate,subtype=info.subtype,format='FLAC')
 decoded,checkrate=sf.read(dest,dtype='int32',always_2d=True)
 assert rate==checkrate and np.array_equal(pcm,decoded),f'PCM verification failed: {path}'
 item.update(url='library-audio/'+dest.name,duration=round(len(pcm)/rate,3),sampleRate=rate)
 return dest.stat().st_size
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:sizes=list(pool.map(encode,jobs))
originals={canonical(i.get('studyPath','')):i for i in items if i['kind']=='originals'}
training_neutral={i['source']:i for i in items if i['kind']=='training' and i['role']=='neutral'}
for item in items:
 if item['kind'] in ('edits','turchet'):
  path=canonical(item['studyPath']);ref=references.get(path) or ref_by_source.get((item['family'],item['source'],item['segment']))
  if ref in originals:item['referenceId']=originals[ref]['id']
 if item['kind']=='training' and item['role']!='neutral' and item['source'] in training_neutral:item['referenceId']=training_neutral[item['source']]['id']
manifest={'maxAlpha':12,'audioFormat':'Lossless FLAC; decoded PCM verified identical to the source WAV. No normalization or resampling.','counts':dict(collections.Counter(i['kind'] for i in items)),'items':items}
(OUT/'library.json').write_text(json.dumps(manifest,separators=(',',':'),ensure_ascii=False)+'\n')
print('Library:',manifest['counts'],'FLAC MB:',round(sum(sizes)/1e6,1),'reference links:',sum('referenceId' in i for i in items),flush=True)
