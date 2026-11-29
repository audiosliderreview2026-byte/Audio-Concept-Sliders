"""Build the static showcase from de-identified ratings and exact study playback WAVs.
Run from the repository root after fetching app_audio:
python demo/build_demo.py
"""
from pathlib import Path
import argparse,sqlite3,json,shutil,hashlib
import numpy as np
import pandas as pd
from scipy.io import wavfile
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audio-root',type=Path,default=ROOT/'app');a=p.parse_args()
c=sqlite3.connect((ROOT/'data/subjective/results_anonymized.sqlite').as_uri()+'?mode=ro',uri=True)
rows=c.execute("""SELECT t.prolific_id,t.phase,t.payload FROM trial_data t JOIN participants p USING(prolific_id)
WHERE t.section='test' AND p.is_internal_test=0 AND (SELECT COUNT(*) FROM trial_data q WHERE q.prolific_id=t.prolific_id AND q.phase=t.phase AND q.section='test')>=CASE t.phase WHEN 'phase1' THEN 234 WHEN 'phase2' THEN 190 ELSE 180 END""").fetchall()
phase={k:[] for k in ['phase1','phase2','phase3']}
for pid,ph,payload in rows:
 d=json.loads(payload);d['participant']=pid;phase[ph].append(d)
x=pd.DataFrame(phase['phase2']);x=x.loc[x.alpha.notna() & x.heard_sound_A.eq(True)&x.heard_sound_B.eq(True)].copy()
x['shift']=np.where(x.sound_A_role.eq('reference'),x.Emotion_B-x.Emotion_A,x.Emotion_A-x.Emotion_B)
x['path']=x.transformed.map(lambda s:s['audioPath']);x['refpath']=x.reference.map(lambda s:s['audioPath'])
g=x.groupby(['source_id','segment','alpha','path','refpath']).agg(mean=('shift','mean'),sd=('shift','std'),n=('participant','nunique')).reset_index()
specs=[('sneakers_metal','second','Sneakers on metal','Walker2 shared','A shared grid source, transformed along the calm–angry direction.',[-2.045,-1.68,1.92,3.37]),('dress_wood','first','Dress shoes on wood','Walker2 shared','The same wooden surface, with several emotional settings.',[-4.91,-3.61,2.14,5.54]),('hay_1','first','Walking on hay','Walker2 diverse','A second kind of source recording, beyond the shared grid centers.',[-5.68,-1.03,3.50,4.49])]
manifest={'cases':[],'selection':{'cohort':int(x.participant.nunique()),'minimumRatings':2,'alphaWindow':[-12,12],'note':'Purposively selected examples with contrasting mean paired emotion ratings. They illustrate successful cases, not typical performance or a uniform monotonic relationship over all coefficients. Each point uses only listeners who rated that exact five-second edit/reference pair.'}}
def asset(path,name):
 source=a.audio_root/path.lstrip('/');target=ROOT/'demo/audio'/f'{name}.wav'
 if not source.exists():raise FileNotFoundError(source)
 shutil.copyfile(source,target)
 rate,raw=wavfile.read(target);v=raw.astype(float)
 if raw.dtype.kind in 'iu':v/=2**(raw.dtype.itemsize*8-1)
 if v.ndim>1:v=np.mean(v,axis=1)
 chunks=np.array_split(v,100);peaks=[float(np.max(np.abs(b))) for b in chunks]
 return {'url':'audio/'+target.name,'sourcePath':path,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'duration':len(v)/rate,'waveform':peaks}
for i,(source,segment,title,family,desc,alphas) in enumerate(specs):
 h=g.loc[g.source_id.eq(source)&g.segment.eq(segment)&g.n.ge(2)].copy();clips=[]
 assert h.refpath.nunique()==1, 'These edits do not share one exact original playback file.'
 for k,alpha in enumerate(alphas):
  row=h.loc[(h.alpha-alpha).abs().idxmin()];assert abs(row.alpha-alpha)<.015
  assert float(row.alpha)*float(row['mean'])>0, 'Review this example: the updated ratings no longer support the intended direction.'
  clips.append(dict(alpha=float(row.alpha),meanShift=float(row['mean']),n=int(row.n),sd=float(row.sd),**asset(row.path,f'case-{i}-edit-{k}')))
 clips.sort(key=lambda v:v['alpha']);original={'alpha':None,**asset(h.refpath.iloc[0],f'case-{i}-original')}
 manifest['cases'].append(dict(id=source,title=title,family=family,description=desc,segment=segment,clips=[v for v in clips if v['alpha']<0]+[original]+[v for v in clips if v['alpha']>0]))
# Phase 3: select a source with well-supported source-level preservation, not a maximum single rating.
y=pd.DataFrame(phase['phase3']);y=y.loc[y.alpha.abs().between(1,5)&y.condition.astype(str).str.contains('background|residual',case=False,regex=True)].copy()
if y.empty:
 y=pd.DataFrame(phase['phase3']);y=y.loc[y.alpha.abs().between(1,5)&y.environment.notna()].copy()
y['quality']=y[['ground_type','walker_identity','environment']].mean(axis=1)
scores=y.groupby('source_id').agg(score=('quality','mean'),n=('quality','count'));scores=scores.loc[scores.n.ge(4)].sort_values('score',ascending=False)
source=scores.index[0];h=y.loc[y.source_id.eq(source)].copy();row=h.iloc[(h.alpha.abs()-3).abs().argmin()]
manifest['preservation']={'title':'A scene, not just footsteps','alpha':float(row.alpha),'sourceId':source,'original':asset(row.reference['audioPath'],'preservation-original'),'edit':asset(row.transformed['audioPath'],'preservation-edit'),'selection':'Source selected using mean preservation across at least four eligible source trials; an edit near |alpha|=3 illustrates the task. Individual ratings are not displayed.'}
(ROOT/'demo/samples.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Built',len(manifest['cases']),'emotion examples and one preservation example; exact PCM levels retained.')
