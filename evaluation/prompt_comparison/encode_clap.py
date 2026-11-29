"""Deterministic all-file CLAP comparison; source files are read-only."""
from pathlib import Path
import os,json,time,math,hashlib
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np,pandas as pd,soundfile as sf,torch
from scipy.signal import resample_poly
from transformers import ClapModel,ClapProcessor
OUT=Path(__file__).resolve().parent
REPO=Path(__file__).resolve().parents[2]
ROOTS={'Generated':REPO/'data/generated_prompt_audio','Edited':REPO/'data/training/prompt_edits'}
rows=[]
for method,root in ROOTS.items():
 for path in sorted(root.rglob('*.wav')):
  parts=path.relative_to(root).parts
  if parts[0] not in ['calm','angry']:continue
  word=parts[1];source=path.stem.rsplit('_'+word,1)[0] if method=='Edited' else path.stem.split('__seed_')[-1].split('__')[0]
  rows.append(dict(method=method,pole=parts[0],adjective=word,source=source,path=str(path),size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
frame=pd.DataFrame(rows);frame.to_csv(OUT/'inventory.csv',index=False)
revision=os.environ.get('CLAP_REVISION', 'main')
model_path=os.environ.get('CLAP_MODEL', 'laion/clap-htsat-unfused')
torch.set_num_threads(6);torch.manual_seed(42);np.random.seed(42)
model=ClapModel.from_pretrained(model_path,revision=revision).eval();processor=ClapProcessor.from_pretrained(model_path,revision=revision)
words=sorted(frame.adjective.unique());texts=[w+' footsteps' for w in words]+[w for w in words]+['footsteps','calm footsteps','angry footsteps']
with torch.inference_mode():text=model.get_text_features(**processor(text=texts,return_tensors='pt',padding=True));text=torch.nn.functional.normalize(text,dim=-1).numpy()
np.savez(OUT/'text_embeddings.npz',embeddings=text,prompts=np.array(texts))
settings=dict(model='laion/clap-htsat-unfused',revision=revision,sample_rate=48000,max_seconds=10,mono='mean of channels',normalization='none beyond CLAP preprocessing',seed=42,counts=frame.groupby(['method','pole','adjective']).size().to_dict().__str__())
(OUT/'settings.json').write_text(json.dumps(settings,indent=2))
key=hashlib.sha256((frame.to_json()+json.dumps(settings,sort_keys=True)).encode()).hexdigest()
cache=OUT/'audio_embeddings.npz';emb=np.zeros((len(frame),512),dtype='float32');done=0
if cache.exists():
 old=np.load(cache)
 if str(old['key'])==key:emb=old['embeddings'];done=int(old['done'])
start=time.time();initial=done
for i in range(done,len(frame),16):
 audios=[]
 for path in frame.path.iloc[i:i+16]:
  x,sr=sf.read(path,dtype='float32',always_2d=True);x=x.mean(axis=1)
  if not len(x):raise ValueError('Empty WAV '+path)
  x=x[:sr*10];g=math.gcd(sr,48000);x=resample_poly(x,48000//g,sr//g) if sr!=48000 else x
  if not np.isfinite(x).all():raise ValueError('Nonfinite WAV '+path)
  audios.append(x.astype('float32'))
 inputs=processor(audios=audios,sampling_rate=48000,return_tensors='pt',padding=True)
 with torch.inference_mode():result=model.get_audio_features(**inputs);result=torch.nn.functional.normalize(result,dim=-1).numpy()
 emb[i:i+len(result)]=result;done=i+len(result)
 if done%160==0 or done==len(frame):
  np.savez(cache,embeddings=emb,done=done,key=np.array(key));elapsed=time.time()-start;rate=(done-initial)/max(elapsed,1)
  print(f'{done}/{len(frame)} clips · {rate:.1f} clips/s · remaining {(len(frame)-done)/max(rate,.01)/60:.1f} min',flush=True)
print('All audio and text embeddings complete.',flush=True)
