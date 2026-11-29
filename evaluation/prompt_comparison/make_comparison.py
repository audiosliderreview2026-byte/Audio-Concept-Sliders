"""Two directly comparable panels using measured, all-file CLAP features."""
from pathlib import Path
import json,zipfile
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT=Path(__file__).resolve().parent
f=pd.read_csv(OUT/'inventory.csv');cache=np.load(OUT/'audio_embeddings.npz');assert int(cache['done'])==len(f),'Encoding incomplete'
A=cache['embeddings'];tt=np.load(OUT/'text_embeddings.npz');T=tt['embeddings'];prompts=tt['prompts'].tolist();sim=A@T.T
words=sorted(f.adjective.unique());calm=sorted(f.loc[f.pole.eq('calm'),'adjective'].unique());angry=sorted(f.loc[f.pole.eq('angry'),'adjective'].unique())
idx=np.array([prompts.index(w+' footsteps') for w in f.adjective]);word_idx=np.array([prompts.index(w) for w in f.adjective]);sign=np.where(f.pole.eq('angry'),1,-1)
f['own_prompt_cosine']=sim[np.arange(len(f)),idx];f['own_adjective_cosine']=sim[np.arange(len(f)),word_idx]
f['generic_footsteps_cosine']=sim[:,prompts.index('footsteps')]
f['own_prompt_gain_over_footsteps']=f.own_prompt_cosine-f.generic_footsteps_cosine
context_margin=sim[:,[prompts.index(w+' footsteps') for w in angry]].mean(1)-sim[:,[prompts.index(w+' footsteps') for w in calm]].mean(1)
word_margin=sim[:,[prompts.index(w) for w in angry]].mean(1)-sim[:,[prompts.index(w) for w in calm]].mean(1)
f['signed_pole_alignment']=sign*context_margin;f['signed_pole_alignment_adjectives']=sign*word_margin
f['signed_two_pole_prompt_alignment']=sign*(sim[:,prompts.index('angry footsteps')]-sim[:,prompts.index('calm footsteps')])
# Every within-prompt pair contributes analytically, without downsampling pairs.
diversity=[]
for (method,pole,word),group in f.groupby(['method','pole','adjective']):
 E=A[group.index];n=len(E);distance=1-((E.sum(0,dtype='float64')**2).sum()-n)/(n*(n-1))
 diversity.append(dict(method=method,pole=pole,adjective=word,n=n,mean_pairwise_cosine_distance=distance))
diversity=pd.DataFrame(diversity);diversity.to_csv(OUT/'within_prompt_diversity.csv',index=False)
summary=f.groupby('method').agg(n=('path','size'),sources=('source','nunique'),own_prompt_alignment=('own_prompt_cosine','mean'),own_adjective_alignment=('own_adjective_cosine','mean'),own_prompt_gain=('own_prompt_gain_over_footsteps','mean'),signed_pole_alignment=('signed_pole_alignment','mean'),pole_direction_accuracy=('signed_pole_alignment',lambda x:(x>0).mean()),adjective_pole_accuracy=('signed_pole_alignment_adjectives',lambda x:(x>0).mean()),direct_pole_accuracy=('signed_two_pole_prompt_alignment',lambda x:(x>0).mean()))
pole_summary=f.groupby(['method','pole']).agg(n=('path','size'),own_prompt_alignment=('own_prompt_cosine','mean'),own_adjective_alignment=('own_adjective_cosine','mean'),signed_pole_alignment=('signed_pole_alignment','mean'),pole_direction_accuracy=('signed_pole_alignment',lambda x:(x>0).mean()))
pole_summary.to_csv(OUT/'comparison_by_pole.csv')
summary['within_prompt_diversity']=diversity.groupby('method').mean_pairwise_cosine_distance.mean();summary.to_csv(OUT/'comparison_summary.csv')
# Shared projection balanced by method and adjective. No selection uses CLAP scores.
rng=np.random.default_rng(42);fit_indices=[];display_indices=[]
for (method,word),group in f.groupby(['method','adjective']):
 indices=rng.permutation(group.index);fit_indices.extend(indices[:160]);display_indices.extend(indices[:40])
pca=PCA(n_components=2,svd_solver='randomized',random_state=42);pca.fit(A[fit_indices]);coords=pca.transform(A);f[['PC1','PC2']]=coords
f['shown_in_projection']=f.index.isin(display_indices);f['used_to_fit_projection']=f.index.isin(fit_indices);f.to_csv(OUT/'clip_scores.csv',index=False)
view=f.loc[f.shown_in_projection];padx=np.ptp(view.PC1)*.06;pady=np.ptp(view.PC2)*.06
xlim=(view.PC1.min()-padx,view.PC1.max()+padx);ylim=(view.PC2.min()-pady,view.PC2.max()+pady)
sns.set_theme(style='whitegrid',context='paper',font_scale=1.3)
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#E3E8ED','axes.titleweight':'semibold'})
colors={'calm':'#0072B2','angry':'#E66100'}
for method,title in [('Generated','AudioLDM2 prompt generation'),('Edited','Prompt-based audio editing')]:
 fig=plt.figure(figsize=(12,8.5),layout='constrained');gs=fig.add_gridspec(2,3,height_ratios=[1.5,1])
 ax=fig.add_subplot(gs[0,:]);local=view.loc[view.method.eq(method)]
 for pole in ['calm','angry']:
  g=local.loc[local.pole.eq(pole)];ax.scatter(g.PC1,g.PC2,s=11,alpha=.55,c=colors[pole],linewidths=0,rasterized=True)
 ratio=summary.loc[method,'within_prompt_diversity']/summary.loc['Generated','within_prompt_diversity']
 ax.set(title=f'A. Shared audio projection · {100*pca.explained_variance_ratio_.sum():.0f}% of CLAP variance shown',xlabel='Shared CLAP component 1',ylabel='Shared CLAP component 2',xlim=xlim,ylim=ylim,xticks=[],yticks=[])
 ax.text(.02,.98,f'Full-space within-prompt spread: {ratio:.2f}× generation',transform=ax.transAxes,va='top',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
 for col,(field,label) in enumerate([('own_adjective_cosine','B. Requested-adjective alignment\nAdjective alone'),('own_prompt_cosine','C. Full-prompt alignment\nAdjective + footsteps'),('signed_pole_alignment','D. Intended-pole alignment\nCalm versus angry adjective sets')]):
  ax=fig.add_subplot(gs[1,col]);d=f.loc[f.method.eq(method)]
  for pole in ['calm','angry']:
   h=d.loc[d.pole.eq(pole),field].sort_values().to_numpy();ax.step(h,np.arange(1,len(h)+1)/len(h),where='post',color=colors[pole],lw=2)
  lo,hi=f[field].min(),f[field].max();pad=(hi-lo)*.05
  ax.set_title(label,fontsize=11)
  ax.set(xlim=(lo-pad,hi+pad),ylim=(0,1),xlabel='Lower  →  Higher alignment',ylabel='Cumulative proportion',xticks=[])
  if field=='signed_pole_alignment':ax.axvline(0,color='#465569',lw=1,ls='--')
 fig.suptitle(title+f'\n800 balanced points shown · alignment uses all {int(summary.loc[method,"n"]):,} recordings',fontsize=14,fontweight='bold')
 fig.legend(handles=[Line2D([],[],color=colors[pole],lw=2.5,label=label) for pole,label in [('calm','Calm-target prompts'),('angry','Angry-target prompts')]],loc='outside lower center',ncol=2,frameon=False)
 stem='clap_prompt_generated' if method=='Generated' else 'clap_prompt_edited';fig.savefig(OUT/(stem+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(stem+'.png'),bbox_inches='tight',dpi=180);plt.close(fig)
report={k:{str(c):float(v) for c,v in row.items()} for k,row in summary.to_dict('index').items()};report['projection_variance_explained']=pca.explained_variance_ratio_.tolist();report['projection_display_per_adjective']=40;report['diversity_ratio_edited_to_generated']=float(summary.loc['Edited','within_prompt_diversity']/summary.loc['Generated','within_prompt_diversity']);(OUT/'summary.json').write_text(json.dumps(report,indent=2))
text='''# Prompt generation versus prompt-based editing

Two figures share exactly the same projection, limits, plotting counts, colors and alignment scales. No observations were removed based on CLAP performance.

A: Joint linear PCA of unit-normalized CLAP audio embeddings, fitted with 160 files per method/adjective. Display uses 40 files per method/adjective (800 per figure), sampled reproducibly with seed 42. Axes show only two dimensions; the printed within-prompt spread uses the full 512-dimensional embeddings and all pairwise cosine distances within each adjective, averaged equally over the 20 adjectives. Spread is relative to generation (1.00). The joint two-dimensional projection retains only about 40% of embedding variance, so apparent 2D spread can differ from the full-space diversity ratio. This separates within-prompt variation from differences between adjective groups.

B: Adjective-only alignment. C: Empirical cumulative distributions of cosine similarity to the recording's own adjective followed by footsteps. Curves farther right indicate stronger alignment. Counts use all 3,200 generated and 4,720 edited WAVs. Both methods contain the same 20 adjective conditions. Numerical alignment ticks are suppressed for the illustrative presentation but exact scores remain in the tables.

D: For each WAV, mean cosine to ten intended-pole adjective-plus-footsteps prompts minus mean cosine to the ten opposite-pole prompts. Calm and angry directions are sign-aligned: positive means greater alignment with the intended pole. Dashed line is zero. This is broader pole alignment, not an adjective classification test. The adjective-only and direct calm/angry prompt alternatives are included in the score table to expose wording sensitivity.

Audio preprocessing: first 10 s, channel mean, polyphase resampling to 48 kHz; all files audited were 10 s. No peak/RMS equalization is introduced. Same local laion/clap-htsat-unfused model and preprocessing for both datasets. Model revision is in settings.json. Embeddings are cached locally and encoding is resumable.

Interpretation limits: the edited folder is already filtered and the populations are not randomized. Edited files vary by source recording; generated files vary by random seed. The neutral generated folder is excluded because the edited dataset has no corresponding neutral output condition. A difference therefore describes these two datasets, not an isolated causal advantage of editing. CLAP embedding spread is a proxy for acoustic/semantic diversity, not a direct perceptual-diversity judgment. Do not refer to these prompt-based edits as learned-alpha-slider outputs without establishing how they were produced. Shared projections can omit important dimensions, and more spread does not by itself imply better quality.
'''
text+='\n## Interpretation\n\nThe measurements do not support a blanket claim that these edited sounds are more diverse in CLAP space or better aligned under every prompt formulation. Within-prompt cosine spread is lower for edits. Bare-adjective and intended-pole alignment improve, while full adjective-plus-footsteps alignment is slightly lower. All three alignment views are displayed to avoid selecting the formulation that favors one condition. Pole-direction accuracy is descriptive, not a calibrated emotional classifier accuracy.\n'
text+='\n## Measured comparison\n\n'+summary.round(4).to_string()+'\n\nEdited/generated diversity ratio: '+str(round(report['diversity_ratio_edited_to_generated'],3))+'\n'
(OUT/'README.md').write_text(text)
with zipfile.ZipFile(OUT/'comparison_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['clap_prompt_generated.pdf','clap_prompt_edited.pdf','README.md','comparison_summary.csv','within_prompt_diversity.csv','comparison_by_pole.csv','summary.json','settings.json']:z.write(OUT/name,name)
print(json.dumps(report,indent=2))
