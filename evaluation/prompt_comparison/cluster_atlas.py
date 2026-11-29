from pathlib import Path
import json,zipfile,shutil
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent
f=pd.read_csv(R/'clip_scores.csv');c=np.load(R/'audio_embeddings.npz');assert int(c['done'])==len(f)
E=c['embeddings'];residual=np.empty_like(E);rows=[];rng=np.random.default_rng(42);fit=[];display={}
for (method,pole,word),g in f.groupby(['method','pole','adjective']):
 a=E[g.index].astype('float64');center=a.mean(0);centered=a-center;residual[g.index]=centered
 radius=float(np.sqrt(np.sum(centered**2)/(len(a)-1)))
 rows.append(dict(method=method,pole=pole,adjective=word,n=len(g),rms_radius_512=radius,mean_pairwise_cosine_distance=radius**2))
 indices=rng.permutation(g.index);fit.extend(indices[:160]);display[method,word]=indices[:80]
stats=pd.DataFrame(rows);assert len(stats)==40;stats.to_csv(R/'clap_cluster_sizes.csv',index=False)
pca=PCA(n_components=2,svd_solver='randomized',random_state=42).fit(residual[fit]);xy=pca.transform(residual)
shown=np.concatenate(list(display.values()));extent=np.max(np.abs(xy[shown]),axis=0)*1.06
sns.set_theme(style='white',context='paper',font_scale=1.0)
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'semibold'})
colors={'Generated':'#0072B2','Edited':'#E66100'}
calm=sorted(f.loc[f.pole.eq('calm')].adjective.unique());angry=sorted(f.loc[f.pole.eq('angry')].adjective.unique())
fig,axes=plt.subplots(10,4,figsize=(11,15),sharex=True,sharey=True,layout='constrained')
for row in range(10):
 for block,word in enumerate([calm[row],angry[row]]):
  for offset,method in enumerate(['Generated','Edited']):
   ax=axes[row,block*2+offset];points=xy[display[method,word]];s=stats.loc[stats.method.eq(method)&stats.adjective.eq(word)].iloc[0]
   ax.scatter(points[:,0],points[:,1],s=6,alpha=.55,color=colors[method],linewidths=0,rasterized=True)
   ax.axhline(0,color='#D5DDE5',lw=.45);ax.axvline(0,color='#D5DDE5',lw=.45)
   ax.set(xlim=(-extent[0],extent[0]),ylim=(-extent[1],extent[1]),xticks=[],yticks=[])
   ax.set_title(word,fontsize=9,pad=2)
   ax.text(.02,.96,f'R512 = {s.rms_radius_512:.3f}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.8))
   if row==0:ax.set_xlabel(method+' · '+str(int(s.n))+' per adjective',fontsize=9);ax.xaxis.set_label_position('top')
fig.suptitle('Twenty adjective groups per regime\nCalm adjectives: generated | edited     ·     Angry adjectives: generated | edited',fontsize=14,fontweight='bold')
fig.supxlabel(f'All clouds centered separately · same PCA and axes · 80 samples shown per group\nR512: full-space RMS radius using all samples; projection retains {100*pca.explained_variance_ratio_.sum():.0f}% of within-group variance',fontsize=10)
fig.savefig(R/'clap_adjective_cluster_atlas.pdf',bbox_inches='tight');fig.savefig(R/'clap_adjective_cluster_atlas.png',bbox_inches='tight',dpi=150);plt.close(fig)
# Compact companion: full-space size, connected by adjective, independent of projection.
pair=stats.pivot(index=['pole','adjective'],columns='method',values='rms_radius_512').reset_index()
fig,ax=plt.subplots(figsize=(7.8,6.6),layout='constrained');words=calm+angry
for y,word in enumerate(words):
 h=pair.loc[pair.adjective.eq(word)].iloc[0];ax.plot([h.Generated,h.Edited],[y,y],color='#A4ADB9',lw=1)
 ax.scatter([h.Generated,h.Edited],[y,y],color=[colors['Generated'],colors['Edited']],s=25,zorder=3)
ax.set(yticks=range(20),yticklabels=words,xlabel='Full CLAP-space within-adjective RMS radius',title='Cluster size without projection');ax.invert_yaxis();ax.axhline(9.5,color='.7',lw=.8)
ax.legend(handles=[Line2D([],[],marker='o',color=colors[m],ls='',label=m) for m in colors],loc='best',frameon=False)
fig.savefig(R/'clap_adjective_cluster_sizes.pdf',bbox_inches='tight');fig.savefig(R/'clap_adjective_cluster_sizes.png',bbox_inches='tight',dpi=180);plt.close(fig)
# Requested-pole / CLAP-preferred-pole probabilities, averaged within adjective first.
# Recover angry-minus-calm contrast from the sign-aligned requested-pole score.
f['angry_preferred']=np.where(f.pole.eq('angry'),f.signed_pole_alignment,-f.signed_pole_alignment)>0
by_word=f.groupby(['method','pole','adjective']).agg(p_angry=('angry_preferred','mean'),prompt_score=('own_prompt_cosine','mean'),n=('path','size')).reset_index()
by_word.to_csv(R/'clap_response_by_adjective.csv',index=False)
responses=by_word.groupby(['method','pole']).p_angry.mean();conf=[]
fig=plt.figure(figsize=(10,7.8),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1.35,1])
for col,method in enumerate(['Generated','Edited']):
 matrix=np.array([[1-responses.loc[method,'calm'],responses.loc[method,'calm']],[1-responses.loc[method,'angry'],responses.loc[method,'angry']]])
 ax=fig.add_subplot(gs[0,col]);sns.heatmap(matrix*100,annot=np.array([[f'{100*v:.1f}%' for v in row] for row in matrix]),fmt='',vmin=0,vmax=100,cmap='Blues' if method=='Generated' else 'Oranges',cbar=False,square=True,linewidths=1,annot_kws={'fontsize':15},ax=ax)
 ax.set(xticklabels=['Calm','Angry'],yticklabels=['Calm prompts','Angry prompts'],xlabel='CLAP-preferred pole',ylabel='Requested pole' if col==0 else '',title=method)
 ax.tick_params(axis='y',rotation=0)
 for i,pole in enumerate(['calm','angry']):conf.append(dict(method=method,requested_pole=pole,prefers_calm=matrix[i,0],prefers_angry=matrix[i,1]))
pd.DataFrame(conf).to_csv(R/'clap_pole_response.csv',index=False)
ax=fig.add_subplot(gs[1,:]);sets=[('calm','Calm adjective prompts'),('angry','Angry adjective prompts'),('all','All 20 adjective prompts')];scores=[]
for y,(pole,label) in enumerate(sets):
 h=by_word if pole=='all' else by_word.loc[by_word.pole.eq(pole)];a=h.groupby('method').prompt_score.mean()
 ax.plot([a.Generated,a.Edited],[y,y],color='#A4ADB9',lw=1.5);ax.scatter([a.Generated,a.Edited],[y,y],color=[colors['Generated'],colors['Edited']],s=65,zorder=3)
 for method in colors:scores.append(dict(group=pole,method=method,mean_of_adjective_means=a[method]))
ax.set(yticks=range(3),yticklabels=[x[1] for x in sets],xlabel='Mean CLAP alignment with the exact adjective + footsteps →',title='Exact requested prompt · average within adjective, then across adjectives');ax.invert_yaxis()
ax.legend(handles=[Line2D([],[],marker='o',color=colors[m],ls='',label=m) for m in colors],loc='best',frameon=False)
fig.suptitle('Does changing the requested emotion change the CLAP response?',fontsize=15,fontweight='bold')
fig.savefig(R/'clap_alignment_target_response.pdf',bbox_inches='tight');fig.savefig(R/'clap_alignment_target_response.png',bbox_inches='tight',dpi=180);plt.close(fig)
pd.DataFrame(scores).to_csv(R/'clap_exact_prompt_summary.csv',index=False)
summary=pair.groupby('pole')[['Generated','Edited']].mean();summary['Edited/Generated']=summary.Edited/summary.Generated
text='''# Alternative CLAP presentation

## Cluster atlas

The 40 groups are defined by the known adjective folders, not discovered by an unsupervised clustering algorithm. There are 20 generated and 20 edited groups. Calm adjectives occupy the left pair of columns; angry adjectives the right pair. Every group is centered on its OWN 512-dimensional mean before a SHARED PCA is fitted with equal method/adjective support (160 per group). This removes differences between group centroids from the dispersion comparison. Every miniature uses identical axes and 80 reproducibly sampled points (seed 42). No size-normalization of individual clouds is performed.

R512 is sqrt(sum ||embedding - group mean||² / (n-1)), calculated using every available unit-normalized audio embedding, not only the displayed points. It is a dimensionless full-space RMS radius (sample covariance trace square root); its square equals mean pairwise cosine distance for unit vectors. It is not the radius of the projected 2D cloud. CLAP-space dispersion remains a proxy, not perceptual variety. The companion size plot directly compares these full-space values adjective by adjective, without relying on projection geometry.

## Alignment

Top: for each recording, CLAP preference is determined by comparing its mean similarity to ten calm adjective+footsteps texts versus ten angry adjective+footsteps texts. Each adjective's fraction preferring calm/angry is computed first; fractions are then equally averaged over the ten adjectives of the requested pole. These are CLAP preferences, not human labels or probabilities calibrated by CLAP. Rows sum to 100%.

Bottom: exact own-adjective+footsteps cosine is averaged within adjective and regime, then equally over calm adjectives, angry adjectives, and all 20. This retains the exact-prompt comparison rather than replacing it with a more favorable pole score. A regime that favors angry descriptions regardless of the requested pole will have similar rows. A successful controllable response would be more diagonal. No adjectives or samples are removed on the basis of outcome.

The edited and generated source populations remain different and the edited collection was already filtered. Comparisons describe these datasets rather than proving a causal editing advantage. All measurements use the previously cached CLAP checkpoint, preprocessing and 7,920 non-neutral WAVs. No new CLAP scoring was necessary.

## Full-space sizes by pole

'''+summary.to_string()+'\n\n## CLAP responses\n\n'+pd.DataFrame(conf).to_string(index=False)+'\n'
(R/'CLUSTER_ATLAS_NOTES.md').write_text(text)
with zipfile.ZipFile(R/'clap_cluster_atlas_and_alignment.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['clap_adjective_cluster_atlas.pdf','clap_adjective_cluster_sizes.pdf','clap_alignment_target_response.pdf','clap_cluster_sizes.csv','clap_response_by_adjective.csv','clap_pole_response.csv','clap_exact_prompt_summary.csv','CLUSTER_ATLAS_NOTES.md']:z.write(R/name,name)
for name in ['clap_adjective_cluster_atlas.pdf','clap_adjective_cluster_sizes.pdf','clap_alignment_target_response.pdf']:shutil.copy2(R/name,Path('thesis_results/vivid_revision/fig')/name)
print(pd.DataFrame(conf).to_string(index=False));print(summary.to_string())
