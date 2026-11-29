from pathlib import Path
import time,zipfile,shutil,json
import numpy as np,pandas as pd,soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import periodogram
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent;f=pd.read_csv(R/'inventory.csv');cache=R/'rhythm_features.npz'
# 10-ms RMS energy frames, 20-ms envelope smoothing, fixed 0.5–5 Hz band.
if cache.exists():
 c=np.load(cache);env=c['envelopes'];spec=c['spectra'];freq=c['frequencies']
 assert len(env)==len(f)
else:
 envelopes=[];spectra=[];start=time.time()
 for k,path in enumerate(f.path):
  x,sr=sf.read(path,dtype='float32');assert sr==16000 and x.ndim==1 and len(x)==160000
  x=x-x.mean();e=np.sqrt((x.reshape(1000,160).astype('float64')**2).mean(1));e=gaussian_filter1d(e,2)
  envelopes.append((e/max(np.quantile(e,.99),1e-12)).astype('float32'))
  frequencies,power=periodogram(e-e.mean(),fs=100,window='hann',detrend=False,scaling='spectrum')
  band=(frequencies>=.5)&(frequencies<=5);v=power[band];v=v/max(v.sum(),1e-24);spectra.append(v.astype('float32'))
  if (k+1)%1600==0:print(f'Envelopes {k+1}/{len(f)} · {time.time()-start:.1f}s',flush=True)
 env=np.stack(envelopes);spec=np.stack(spectra);freq=frequencies[band]
 np.savez(cache,envelopes=env,spectra=spec,frequencies=freq)
# Use square-root normalized modulation power (Hellinger representation).
# Average squared distance = exact phase-insensitive spectrum diversity.
features=np.sqrt(spec);f['dominant_modulation_hz']=freq[np.argmax(spec,axis=1)];f['modulation_peak_concentration']=spec.max(1);f['envelope_cv']=env.std(1)/np.maximum(env.mean(1),1e-12)
rows=[]
for (method,pole,word),g in f.groupby(['method','pole','adjective']):
 a=features[g.index].astype('float64');n=len(a);div=((a-a.mean(0))**2).sum()/(n-1)
 # This equals mean pairwise squared Hellinger distance (factor 1/2 included).
 e=env[g.index].astype('float64');e=e-e.mean(1,keepdims=True);e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-12)
 aligned=1-((e.sum(0)**2).sum()-n)/(n*(n-1))
 rows.append(dict(method=method,pole=pole,adjective=word,n=n,modulation_diversity=div,dominant_rate_sd=g.dominant_modulation_hz.std(),dominant_rate_iqr=g.dominant_modulation_hz.quantile(.75)-g.dominant_modulation_hz.quantile(.25),median_dominant_rate=g.dominant_modulation_hz.median(),mean_envelope_cv=g.envelope_cv.mean(),mean_peak_concentration=g.modulation_peak_concentration.mean(),start_aligned_envelope_diversity=aligned))
stats=pd.DataFrame(rows);stats.to_csv(R/'rhythm_by_adjective.csv',index=False);f.to_csv(R/'rhythm_clip_features.csv',index=False)
pair=stats.pivot(index=['pole','adjective'],columns='method',values=['modulation_diversity','dominant_rate_sd','start_aligned_envelope_diversity'])
pair.columns=['_'.join(c) for c in pair.columns];pair=pair.reset_index()
for field in ['modulation_diversity','dominant_rate_sd','start_aligned_envelope_diversity']:pair[field+'_ratio']=pair[field+'_Edited']/pair[field+'_Generated']
pair.to_csv(R/'rhythm_paired_adjectives.csv',index=False)
sns.set_theme(style='whitegrid',context='paper',font_scale=1.15);plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'semibold','grid.color':'#E4E9EE'})
colors={'Generated':'#0072B2','Edited':'#E66100'}
# All mellow clips contribute to quantitative views. Fixed equal count for heatmap display.
fig=plt.figure(figsize=(10,9),layout='constrained');gs=fig.add_gridspec(3,2,height_ratios=[1,1.1,.9]);rng=np.random.default_rng(42)
for col,method in enumerate(['Generated','Edited']):
 g=f.loc[f.method.eq(method)&f.adjective.eq('mellow')];indices=rng.choice(g.index,80,replace=False)
 indices=indices[np.argsort(f.loc[indices,'dominant_modulation_hz'].to_numpy(),kind='stable')]
 ax=fig.add_subplot(gs[0,col]);ax.imshow(np.minimum(env[indices],1),aspect='auto',origin='lower',extent=[0,10,0,80],cmap='magma',vmin=0,vmax=1)
 ax.set(title=method+' · mellow',xlabel='Time (s)',ylabel='80 clips · sorted by modulation rate',yticks=[])
 ax=fig.add_subplot(gs[1,col]);z=spec[indices];z=z/np.maximum(z.max(1,keepdims=True),1e-12)
 ax.imshow(z,aspect='auto',origin='lower',extent=[freq[0]-.05,freq[-1]+.05,0,80],cmap='magma',vmin=0,vmax=1)
 ax.set(xlabel='Energy modulation frequency (Hz)',ylabel='Same clips · relative spectral power',yticks=[])
 ax=fig.add_subplot(gs[2,col]);values=g.dominant_modulation_hz
 ax.hist(values,bins=np.arange(.45,5.16,.1),weights=np.ones(len(g))/len(g),color=colors[method],alpha=.85)
 s=stats.loc[stats.method.eq(method)&stats.adjective.eq('mellow')].iloc[0]
 ax.set(xlabel='Dominant energy-modulation rate (Hz)',ylabel='Fraction of all mellow clips',xlim=(.45,5.15),ylim=(0,1))
 ax.text(.97,.95,f'n={len(g)}\nSD={s.dominant_rate_sd:.2f} Hz\nSpectral diversity={s.modulation_diversity:.3f}',transform=ax.transAxes,ha='right',va='top',fontsize=10)
fig.suptitle('Same texture diversity does not imply the same rhythm diversity\nMellow prompts · energy envelopes and repetition patterns',fontsize=14,fontweight='bold')
fig.savefig(R/'mellow_rhythm_comparison.pdf',bbox_inches='tight');fig.savefig(R/'mellow_rhythm_comparison.png',bbox_inches='tight',dpi=160);plt.close(fig)
# Prompt-matched comparison for all 20 adjectives; no prompt selected on outcome.
fig,axes=plt.subplots(1,2,figsize=(10,7.8),layout='constrained');words=sorted(stats.loc[stats.pole.eq('calm')].adjective.unique())+sorted(stats.loc[stats.pole.eq('angry')].adjective.unique())
for ax,field,title in zip(axes,['modulation_diversity','dominant_rate_sd'],['Modulation-pattern diversity','Variation in dominant repetition rate']):
 for y,word in enumerate(words):
  h=pair.loc[pair.adjective.eq(word)].iloc[0];x=h[field+'_Generated'];v=h[field+'_Edited'];ax.plot([x,v],[y,y],color='#9EAAB8',lw=1)
  ax.scatter([x,v],[y,y],color=[colors['Generated'],colors['Edited']],s=28,zorder=3)
 ax.set(yticks=range(20),yticklabels=words,title=title,xlabel='Mean pairwise squared Hellinger distance' if field=='modulation_diversity' else 'SD across clips (Hz)');ax.invert_yaxis();ax.axhline(9.5,color='.7',lw=.8)
fig.suptitle('Temporal variety · compare the same adjective',fontsize=14,fontweight='bold')
fig.legend(handles=[Line2D([],[],marker='o',color=colors[m],ls='',label=m) for m in colors],loc='outside lower center',ncol=2,frameon=False)
fig.savefig(R/'rhythm_diversity_by_adjective.pdf',bbox_inches='tight');fig.savefig(R/'rhythm_diversity_by_adjective.png',bbox_inches='tight',dpi=180);plt.close(fig)
notes='''# Temporal variety rather than timbral variety

The hypothesis is that prompt generation changes texture while repeating similar event timing across seeds. These analyses specifically inspect slow temporal energy patterns; they do not use CLAP.

All supplied 10-second clips are measured. The waveform DC mean is removed, non-overlapping 10-ms RMS frames are formed, and the envelope is smoothed with a 20-ms Gaussian. Mean-subtracted envelope power is measured with a Hann periodogram from 0.5 to 5 Hz (true 0.1-Hz bin spacing). Power is normalized to sum to one in that band. This representation is invariant to global gain and relatively insensitive to the starting phase. It retains repetition-rate and harmonic structure, though timbre and envelope shape can still affect it.

Within each adjective and regime, spectral-pattern variety is mean pairwise squared Hellinger distance, computed exactly from the square-root normalized spectra. Rate variation is the across-clip standard deviation of the strongest modulation frequency in the same fixed band. These are energy-modulation rates, NOT validated footstep counts or exact H2H. Harmonics, double impacts and backgrounds can move the spectral maximum. Envelope CV and spectral peak concentration are exported for diagnostics; no file is excluded on these quantities. Between-adjective differences do not enter a within-adjective diversity score.

The mellow figure uses 80 deterministic random clips per method for displays (seed 42), sorted by dominant modulation frequency for legibility. RMS envelopes are scaled individually by their 99th percentile; spectral heatmaps by each spectrum's peak, with identical scales for both methods. Histograms and statistics use all mellow recordings. Histograms share bins and normalization; differing sample sizes do not set bar heights. The 20-adjective figure reports both regimes for every adjective, including any that disagree with the expected pattern.

This is a temporal-diversity diagnostic rather than proof of literal reuse of the same rhythm. Listening and review of detected onset times remain needed to interpret cadence, especially where clips contain weak/non-footstep events. The source-recording versus random-seed and pre-filtering differences between these datasets remain.

## Mellow results

'''+stats.loc[stats.adjective.eq('mellow')].to_string(index=False)+'\n\n## Equal-adjective ratio summaries\n\n'+pair.filter(like='_ratio').mean().to_string()+'\n'
(R/'RHYTHM_METHODS.md').write_text(notes)
with zipfile.ZipFile(R/'rhythm_comparison.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['mellow_rhythm_comparison.pdf','rhythm_diversity_by_adjective.pdf','RHYTHM_METHODS.md','rhythm_by_adjective.csv','rhythm_paired_adjectives.csv']:z.write(R/name,name)
for name in ['mellow_rhythm_comparison.pdf','rhythm_diversity_by_adjective.pdf']:shutil.copy2(R/name,Path('thesis_results/vivid_revision/fig')/name)
print(stats.loc[stats.adjective.eq('mellow')].to_string(index=False));print(pair.filter(like='_ratio').mean().to_string())
