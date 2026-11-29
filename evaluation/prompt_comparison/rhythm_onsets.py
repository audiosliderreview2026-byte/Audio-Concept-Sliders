from pathlib import Path
import os
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/codex-numba-spectrogram')
import numpy as np,pandas as pd,soundfile as sf
from scipy.signal import stft,find_peaks
from scipy.ndimage import gaussian_filter1d
from librosa.filters import mel
import matplotlib.pyplot as plt
import seaborn as sns
import json,zipfile,shutil,time
R=Path(__file__).resolve().parent;f=pd.read_csv(R/'inventory.csv');cache=R/'onset_rhythm_features.npz'
if cache.exists():
 c=np.load(cache);onsets=c['onsets']
else:
 bank=mel(sr=16000,n_fft=512,n_mels=64,fmin=50,fmax=7600);onsets=[];start=time.time()
 for k,path in enumerate(f.path):
  x,sr=sf.read(path,dtype='float32');assert sr==16000 and len(x)==160000
  _,_,z=stft(x,fs=sr,window='hann',nperseg=512,noverlap=352,boundary='zeros',padded=True)
  power=bank@(abs(z)**2);db=10*np.log10(np.maximum(power,max(power.max()*1e-8,1e-20)))
  # Positive log-spectral change over 20 ms, pooled over mel bands.
  e=gaussian_filter1d(np.maximum(db[:,2:]-db[:,:-2],0).mean(0),1)
  e=np.r_[0,0,e][:1000];e=e/max(float(e.max()),1e-12);onsets.append(e.astype('float32'))
  if (k+1)%1600==0:print(f'Onset envelopes {k+1}/{len(f)} · {time.time()-start:.1f}s',flush=True)
 onsets=np.stack(onsets);np.savez(cache,onsets=onsets)
rows=[];peaks={}
for i,e in enumerate(onsets):
 p,_=find_peaks(e,distance=20,prominence=.15,height=.2);t=p/100.;gaps=np.diff(t);peaks[i]=t.tolist()
 rows.append(dict(n_candidate_onsets=len(p),median_ioi_s=np.median(gaps) if len(p)>=3 else np.nan,ioi_cv=np.std(gaps)/np.mean(gaps) if len(p)>=3 else np.nan,candidate_times=json.dumps(t.tolist())))
f=f.join(pd.DataFrame(rows));f.to_csv(R/'onset_rhythm_clip_features.csv',index=False)
s=f.groupby(['method','pole','adjective']).agg(n=('path','size'),n_with_3_candidates=('median_ioi_s','count'),median_count=('n_candidate_onsets','median'),mean_count=('n_candidate_onsets','mean'),count_sd=('n_candidate_onsets','std'),median_IOI=('median_ioi_s','median'),between_clip_IOI_sd=('median_ioi_s','std'),median_within_clip_cv=('ioi_cv','median')).reset_index();s.to_csv(R/'onset_rhythm_by_adjective.csv',index=False)
sns.set_theme(style='whitegrid',context='paper',font_scale=1.15);plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'semibold','grid.color':'#E3E8EF'})
colors={'Generated':'#0072B2','Edited':'#E66100'};fig,axes=plt.subplots(2,2,figsize=(10.2,7.7),layout='constrained');rng=np.random.default_rng(42)
for col,method in enumerate(['Generated','Edited']):
 h=f.loc[f.method.eq(method)&f.adjective.eq('mellow')];ids=rng.choice(h.index,40,replace=False);ids=sorted(ids,key=lambda i:(f.loc[i,'n_candidate_onsets'],f.loc[i,'median_ioi_s']))
 ax=axes[0,col];ax.eventplot([peaks[i] for i in ids],colors=colors[method],linelengths=.8,linewidths=.8)
 ax.set(title=method+' · mellow',xlim=(0,10),xlabel='Time (s)',ylabel='40 randomly selected clips\nsorted by candidate count')
 ax=axes[1,col];values=h.median_ioi_s.dropna()
 ax.hist(values,bins=np.arange(0,2.61,.1),weights=np.ones(len(values))/max(len(values),1),color=colors[method],alpha=.85)
 q=s.loc[s.method.eq(method)&s.adjective.eq('mellow')].iloc[0]
 ax.set(xlim=(0,2.6),ylim=(0,1),xlabel='Median candidate inter-onset interval (s)',ylabel='Fraction of eligible clips')
 ax.text(.98,.97,f'Eligible: {int(q.n_with_3_candidates)}/{int(q.n)}\nCount: {q.median_count:.0f} median\nBetween-clip IOI SD: {q.between_clip_IOI_sd:.3f} s',transform=ax.transAxes,va='top',ha='right',fontsize=10)
fig.suptitle('Candidate impact timing · a diagnostic, not validated footstep segmentation',fontsize=14,fontweight='bold')
fig.savefig(R/'mellow_candidate_onsets.pdf',bbox_inches='tight');fig.savefig(R/'mellow_candidate_onsets.png',bbox_inches='tight',dpi=180);plt.close(fig)
# Envelope panels for twelve reproducible examples, for detection validation.
fig,axes=plt.subplots(6,2,figsize=(11,10),sharex=True,layout='constrained');selection=[]
for col,method in enumerate(['Generated','Edited']):
 ids=rng.choice(f.loc[f.method.eq(method)&f.adjective.eq('mellow')].index,6,replace=False)
 for row,i in enumerate(ids):
  ax=axes[row,col];ax.plot(np.arange(1000)/100,onsets[i],color=colors[method],lw=.9);t=np.array(peaks[i]);ax.scatter(t,np.interp(t,np.arange(1000)/100,onsets[i]),s=12,color='#202632',zorder=3)
  ax.set(title=f'{method} · example {row+1} · {len(t)} candidates',ylim=(-.02,1.05));selection.append(dict(method=method,example=row+1,path=f.loc[i,'path'],candidate_times=peaks[i]))
for ax in axes[-1]:ax.set_xlabel('Time (s)')
fig.suptitle('Inspect onset-strength envelopes before treating candidate peaks as footsteps',fontsize=13,fontweight='bold');fig.savefig(R/'mellow_onset_validation.pdf',bbox_inches='tight');fig.savefig(R/'mellow_onset_validation.png',bbox_inches='tight',dpi=150);plt.close(fig)
pd.DataFrame(selection).to_json(R/'mellow_onset_validation_examples.json',orient='records',indent=2)
text='''# Candidate onset timing diagnostic

This follows the initial RMS-energy analysis because that measure can be dominated by sustained background energy and slow fluctuations. A second representation targets abrupt spectral changes: 64 mel bands from a 32-ms Hann STFT / 10-ms hop; log-power differences over 20 ms are half-wave rectified, averaged across bands, smoothed by 10 ms, and normalized to each recording's maximum. Candidate events are peaks at least 200 ms apart, with height >=0.2 and prominence >=0.15 in that normalized envelope. The fixed log floor is 80 dB below each clip's peak mel power. These settings are applied to every clip; no adjective is selected based on outcome.

Candidate counts, median inter-onset intervals (IOI), and interval coefficient of variation are saved. Clips with fewer than three candidates have undefined median IOI/CV for this diagnostic; eligibility counts are reported. False detections, double impacts and missed soft footsteps are possible. These peaks must be validated against listening and envelope inspection before reporting cadence as footstep timing. The attached validation figure and example-path table support that check. No claim of generated rhythm collapse follows from unvalidated candidate detections.

The mellow raster displays a deterministic random 40 clips per regime (seed 42), sorted by candidate count and IOI. Histograms use every eligible mellow clip, with identical bins and normalization. Raw RMS/modulation diagnostics and their contrary observations remain available rather than being discarded.

'''+s.loc[s.adjective.eq('mellow')].to_string(index=False)+'\n'
(R/'ONSET_RHYTHM_METHODS.md').write_text(text)
with zipfile.ZipFile(R/'rhythm_comparison.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['mellow_rhythm_comparison.pdf','rhythm_diversity_by_adjective.pdf','RHYTHM_METHODS.md','rhythm_by_adjective.csv','rhythm_paired_adjectives.csv','mellow_candidate_onsets.pdf','mellow_onset_validation.pdf','ONSET_RHYTHM_METHODS.md','onset_rhythm_by_adjective.csv','mellow_onset_validation_examples.json']:z.write(R/name,name)
for name in ['mellow_candidate_onsets.pdf','mellow_onset_validation.pdf']:shutil.copy2(R/name,Path('thesis_results/vivid_revision/fig')/name)
print(s.loc[s.adjective.eq('mellow')].to_string(index=False))
