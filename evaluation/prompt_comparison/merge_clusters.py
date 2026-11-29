from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent;f=pd.read_csv(R/'clip_scores.csv');E=np.load(R/'audio_embeddings.npz')['embeddings']
rows=[]
for method,g in f.groupby('method'):
 mu=E[g.index].mean(0,dtype='float64');within=0.;between=0.
 for word,h in g.groupby('adjective'):
  x=E[h.index].astype('float64');center=x.mean(0);within+=((x-center)**2).sum(1).mean()/20;between+=((center-mu)**2).sum()/20
 total=((E[g.index].astype('float64')-mu)**2).sum(1).mean()
 assert np.isclose(total,within+between,atol=1e-7)
 rows.append(dict(method=method,n=len(g),pooled_rms_radius=np.sqrt(total),pooled_variance=total,within_adjective_variance=within,between_adjective_variance=between,between_fraction=between/total))
s=pd.DataFrame(rows);s.to_csv(R/'merged_cluster_decomposition.csv',index=False)
view=f.loc[f.shown_in_projection];xy=view[['PC1','PC2']].to_numpy();pad=np.ptp(xy,axis=0)*.05
sns.set_theme(style='whitegrid',context='paper',font_scale=1.2);plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#E4E8EE'})
fig,axes=plt.subplots(1,2,figsize=(10.5,5.5),sharex=True,sharey=True,layout='constrained')
for ax,method,color in zip(axes,['Generated','Edited'],['#0072B2','#E66100']):
 g=view.loc[view.method.eq(method)];r=s.loc[s.method.eq(method)].iloc[0]
 ax.scatter(g.PC1,g.PC2,s=12,alpha=.5,color=color,linewidths=0,rasterized=True)
 ax.set(title=f'{method} · all 20 adjectives',xlabel='Shared CLAP component 1',xticks=[],yticks=[],xlim=(xy[:,0].min()-pad[0],xy[:,0].max()+pad[0]),ylim=(xy[:,1].min()-pad[1],xy[:,1].max()+pad[1]))
 ax.text(.02,.98,f'Full-space RMS radius: {r.pooled_rms_radius:.3f}\nBetween-adjective contribution: {100*r.between_fraction:.1f}%',transform=ax.transAxes,ha='left',va='top',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
axes[0].set_ylabel('Shared CLAP component 2');fig.suptitle('All adjective groups merged · original uncentered embeddings',fontsize=14,fontweight='bold')
fig.supxlabel('800 balanced points per regime shown · same joint projection and limits\nFull-space measures use every recording; the 2D projection retains 40% of CLAP variance',fontsize=10)
fig.savefig(R/'clap_merged_clusters.pdf',bbox_inches='tight');fig.savefig(R/'clap_merged_clusters.png',bbox_inches='tight',dpi=180);plt.close(fig)
(R/'MERGED_CLUSTERS.md').write_text('''# Merged adjective clusters

Original embeddings are pooled, not the separately centered residuals used in the atlas. The shared 2D PCA and balanced display subset are those of the initial joint analysis (40 clips per adjective per regime). Both axes have identical limits. Full-space statistics use all 3,200 generated / 4,720 edited recordings. Each adjective has the same count within its regime, so this pooling gives equal adjective weights.

Total CLAP squared spread decomposes exactly into mean within-adjective variance plus variance of adjective centroids. Population denominators are used consistently. Pooled RMS radius is the square root of total variance and is not a projected radius. More overall spread can arise from more within-prompt diversity, larger differences between prompts, or both; it does not by itself demonstrate prompt alignment. Two-dimensional widths should not substitute for the full-space measurements.

'''+s.to_string(index=False)+'\n')
print(s.to_string(index=False))
