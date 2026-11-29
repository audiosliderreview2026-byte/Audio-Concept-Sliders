from pathlib import Path
import time,json,hashlib,zipfile
import numpy as np,pandas as pd,soundfile as sf
from scipy.signal import stft
from librosa.filters import mel
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
ROOT=Path(__file__).resolve().parent
f=pd.read_csv(ROOT/'clip_scores.csv');cache=ROOT/'spectrogram_features.npz'
settings=dict(sr=16000,n_fft=512,hop=160,n_mels=64,fmin=50,fmax=7600,time_bins=100,rms_normalization=True,log_floor=1e-10)
key=hashlib.sha256((pd.read_csv(ROOT/'inventory.csv').to_json()+json.dumps(settings,sort_keys=True)).encode()).hexdigest()
if cache.exists() and str(np.load(cache)['key'])==key:
 c=np.load(cache);features=c['features'];spectra=c['spectra']
else:
 bank=mel(sr=16000,n_fft=512,n_mels=64,fmin=50,fmax=7600)
 features=np.zeros((len(f),6400),dtype='float32');spectra=np.zeros((len(f),64),dtype='float32');start=time.time()
 for k,path in enumerate(f.path):
  x,sr=sf.read(path,dtype='float32');assert sr==16000 and x.ndim==1 and len(x)==160000
  rms=np.sqrt(np.mean(x.astype('float64')**2));x=x/max(rms,1e-10)
  _,_,z=stft(x,fs=sr,window='hann',nperseg=512,noverlap=352,boundary='zeros',padded=True)
  power=bank@(np.abs(z)**2)
  # Pool to 100-ms bins, retaining coarse temporal/spectral structure.
  pooled=np.stack([a.mean(1) for a in np.array_split(power,100,axis=1)],axis=1)
  features[k]=(10*np.log10(np.maximum(pooled,1e-10))).ravel()
  spectra[k]=10*np.log10(np.maximum(power.mean(1),1e-10))
  if (k+1)%800==0:print(f'Spectrograms {k+1}/{len(f)} · {time.time()-start:.1f}s',flush=True)
 np.savez(cache,features=features,spectra=spectra,key=np.array(key),settings=np.array(json.dumps(settings)))
rows=[]
for (method,pole,word),g in f.groupby(['method','pole','adjective']):
 for name,data in [('Time-frequency spectrogram',features),('Time-averaged spectrum',spectra),('Spectrogram floor sensitivity (-60 dB)',np.maximum(features,-60))]:
  a=data[g.index].astype('float64');n=len(a)
  # Exact RMS over all distinct pairwise per-coordinate Euclidean distances.
  rms_distance=np.sqrt(2*np.sum((a-a.mean(0))**2)/((n-1)*a.shape[1]))
  rows.append(dict(method=method,pole=pole,adjective=word,metric=name,n=n,rms_pair_distance_db=rms_distance))
d=pd.DataFrame(rows);d.to_csv(ROOT/'spectrogram_diversity_by_prompt.csv',index=False)
summary=d.groupby(['metric','method']).rms_pair_distance_db.mean().unstack();summary['Edited / Generated']=summary.Edited/summary.Generated;summary.to_csv(ROOT/'spectrogram_diversity_summary.csv')
# Same deterministic display sample as the CLAP comparison, equal counts per method/prompt.
view=f.loc[f.shown_in_projection].copy();pca=PCA(n_components=2,svd_solver='randomized',random_state=42)
pca.fit(features[view.index]);coords=pca.transform(features);f[['spectrogram_PC1','spectrogram_PC2']]=coords
sns.set_theme(style='whitegrid',context='paper',font_scale=1.2)
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#E4E8EE','axes.titleweight':'semibold'})
colors={'Generated':'#0072B2','Edited':'#E66100'}
fig=plt.figure(figsize=(10.5,8.5),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1.6,1])
xx=coords[view.index];pad=np.ptp(xx,axis=0)*.05;limits=[(xx[:,i].min()-pad[i],xx[:,i].max()+pad[i]) for i in range(2)]
for col,method in enumerate(['Generated','Edited']):
 ax=fig.add_subplot(gs[0,col]);g=view.loc[view.method.eq(method)];points=coords[g.index]
 ax.scatter(points[:,0],points[:,1],s=11,alpha=.5,color=colors[method],linewidths=0,rasterized=True)
 ax.set(title='Prompt generation' if method=='Generated' else 'Prompt-based editing',xlabel='Shared spectrogram component 1',ylabel='Shared spectrogram component 2',xticks=[],yticks=[],xlim=limits[0],ylim=limits[1])
ax=fig.add_subplot(gs[1,:]);types=['Time-frequency spectrogram','Time-averaged spectrum','Spectrogram floor sensitivity (-60 dB)']
for j,metric in enumerate(types):
 for method,offset in [('Generated',-.12),('Edited',.12)]:
  values=d.loc[d.metric.eq(metric)&d.method.eq(method),'rms_pair_distance_db'];baseline=summary.loc[metric,'Generated']
  # Individual prompt results plus equal-prompt mean. No independent-error CI.
  ax.scatter(np.full(len(values),j+offset),values/baseline,color=colors[method],alpha=.25,s=22)
  ax.plot(j+offset,values.mean()/baseline,marker='D',color=colors[method],ms=8)
ax.axhline(1,color='.45',ls='--',lw=1);ax.set(xticks=[0,1,2],xticklabels=['Spectrogram pattern\n(primary −100 dB floor)','Time-averaged spectrum\n(primary −100 dB floor)','Spectrogram pattern\n(−60 dB floor sensitivity)'],ylabel='Within-prompt diversity\nrelative to generation')
fig.suptitle(f'Acoustic variety beyond CLAP\nShared projection shows {100*pca.explained_variance_ratio_.sum():.0f}% of spectrogram variance',fontsize=15,fontweight='bold')
fig.legend(handles=[Line2D([],[],color=colors[m],marker='o',ls='',label=m) for m in colors],loc='outside lower center',ncol=2,frameon=False)
fig.savefig(ROOT/'spectrogram_diversity_comparison.pdf',bbox_inches='tight');fig.savefig(ROOT/'spectrogram_diversity_comparison.png',bbox_inches='tight',dpi=180);plt.close(fig)
# One combined alignment plot: both axes use text prompts including footsteps.
fig,ax=plt.subplots(figsize=(8.6,6.8),layout='constrained')
reg=[]
for method in ['Generated','Edited']:
 g=view.loc[view.method.eq(method)];allg=f.loc[f.method.eq(method)]
 ax.scatter(g.own_prompt_cosine,g.signed_pole_alignment,s=14,alpha=.3,color=colors[method],linewidths=0,rasterized=True)
 x=allg.own_prompt_cosine.mean();y=allg.signed_pole_alignment.mean()
 ax.scatter([x],[y],marker='D',s=120,color=colors[method],edgecolors='white',linewidths=1.5,zorder=10)
 reg.append(dict(method=method,n=len(allg),mean_prompt_alignment=x,mean_pole_alignment=y))
ax.axhline(0,color='#475569',ls='--',lw=1)
ax.set(title='Prompt and emotional alignment · adjective + footsteps',xlabel='Requested adjective + footsteps alignment →',ylabel='Intended-pole alignment →')
# Common scale across both methods; no numeric ticks needed for the illustration.
ax.set_xticks([]);ax.set_yticks([])
ax.legend(handles=[Line2D([],[],marker='o',color=colors[m],ls='',label=m) for m in colors]+[Line2D([],[],marker='D',color='.2',markeredgecolor='white',ls='',label='Mean over all recordings')],loc='upper left',frameon=True)
fig.savefig(ROOT/'clap_alignment_combined.pdf',bbox_inches='tight');fig.savefig(ROOT/'clap_alignment_combined.png',bbox_inches='tight',dpi=180);plt.close(fig)
pd.DataFrame(reg).to_csv(ROOT/'combined_alignment_summary.csv',index=False)
(ROOT/'spectrogram_settings.json').write_text(json.dumps(settings,indent=2))
report='''# Spectrogram variety and combined CLAP alignment

These figures compare the same two datasets without a new score-based exclusion. All 7,920 target-condition recordings enter numerical summaries. The same deterministic, balanced 800-per-method subset is used for scatter displays. Exact methods, prompts and CLAP revision remain in settings.json and the earlier README.

## Acoustic diversity

Audio is normalized to unit RMS to remove pure gain differences. A 32-ms Hann STFT at 10-ms hop feeds 64 Slaney-normalized mel bands (50–7,600 Hz). Power is pooled into 100 time bins per 10-second clip, converted to dB with a fixed floor of 1e-10, and flattened. The primary distance is the RMS of all distinct pairwise per-coordinate Euclidean distances within each adjective condition, calculated exactly from summed squared deviations. The third displayed comparison repeats the spectrogram-pattern calculation at a higher -60 dB floor to expose sensitivity to low-power bins. The second metric uses the time-averaged mel-power spectrum before conversion to dB; it is less sensitive to when footsteps occur. Neither is a validated measure of perceptual variety or quality. There is no search over representations to choose a favorable outcome.

Top panels share a PCA fitted to the same balanced plotted subset, with identical limits; PCA is only a visualization. Bottom markers show all 20 prompt-conditioned distances and their equal-prompt means, normalized separately for each metric to the generated-set mean. A larger value indicates more variation under the stated representation. The metrics are not interchangeable, and the ratio is not a perceptual effect size. Projection separation between methods is not itself evidence of greater within-method diversity.

## Combined alignment

One plot replaces the three separate alignment displays. Horizontal position is cosine similarity to each recording's own adjective followed by footsteps. Vertical position is mean similarity to the ten intended-pole adjective-plus-footsteps prompts minus the mean similarity to the ten opposite-pole prompts. Higher and farther right indicate stronger alignment on those distinct criteria. No arbitrary average of the two scores is made. The adjective-only result is omitted here because the requested comparison includes footsteps; it remains in the existing score tables. Large diamonds use every recording, not the plotted subset. The dashed line is zero pole preference; exact numeric ticks are hidden for this illustrative view.

## Design limits

Editing varies source recordings while generation varies seeds; the edited collection is already filtered. Differences characterize these supplied datasets, not an isolated causal effect of editing. Spectrogram pattern distances can reflect event timing, spectral content and processing artefacts; RMS normalization removes level only. The size of the spectrogram-pattern difference is strongly floor-dependent (approximately 2.01 at -100 dB, 1.67 at -80 dB, 1.05 at -60 dB); it must not be read as a universal perceptual diversity increase. CLAP alignment remains mixed: edited recordings have a higher mean intended-pole margin but slightly lower full adjective-plus-footsteps alignment. The combined plot preserves that trade-off.

## Results

'''+summary.to_string()+'\n\n'+pd.DataFrame(reg).to_string(index=False)+'\n'
(ROOT/'SPECTROGRAM_COMPARISON.md').write_text(report)
with zipfile.ZipFile(ROOT/'spectrogram_and_alignment_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['spectrogram_diversity_comparison.pdf','clap_alignment_combined.pdf','SPECTROGRAM_COMPARISON.md','spectrogram_diversity_by_prompt.csv','spectrogram_diversity_summary.csv','combined_alignment_summary.csv','spectrogram_settings.json']:z.write(ROOT/name,name)
print(summary.to_string(),flush=True)
