"""Compare the two regimes within adjective before equal-weight aggregation."""
from pathlib import Path
import json,zipfile,shutil
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent
# Distances already use pairs of sounds from one adjective, not pooled adjectives.
d=pd.read_csv(R/'spectrogram_diversity_by_prompt.csv')
paired=d.pivot(index=['metric','pole','adjective'],columns='method',values='rms_pair_distance_db').reset_index()
assert len(paired)==60 and not paired[['Generated','Edited']].isna().any().any()
assert (paired.Generated>0).all()
paired['edited_minus_generated']=paired.Edited-paired.Generated
paired['edited_over_generated']=paired.Edited/paired.Generated
summary=paired.groupby('metric').agg(n_adjectives=('adjective','nunique'),mean_paired_ratio=('edited_over_generated','mean'),median_paired_ratio=('edited_over_generated','median'),mean_paired_difference_db=('edited_minus_generated','mean'),adjectives_edited_more_diverse=('edited_over_generated',lambda x:int((x>1).sum())))
assert summary.n_adjectives.eq(20).all()
paired.to_csv(R/'spectrogram_paired_adjectives.csv',index=False);summary.to_csv(R/'spectrogram_paired_summary.csv')
f=pd.read_csv(R/'clip_scores.csv')
fields=['own_prompt_cosine','signed_pole_alignment']
means=f.groupby(['adjective','pole','method'])[fields].mean().unstack('method')
rows=[]
for (word,pole),r in means.iterrows():
 row=dict(adjective=word,pole=pole)
 for field in fields:
  row[field+'_generated']=r[field,'Generated'];row[field+'_edited']=r[field,'Edited'];row['delta_'+field]=r[field,'Edited']-r[field,'Generated']
 rows.append(row)
a=pd.DataFrame(rows);assert len(a)==20 and a.adjective.nunique()==20
assert not a.isna().any().any()
a.to_csv(R/'alignment_paired_adjectives.csv',index=False)
macro=a[['delta_own_prompt_cosine','delta_signed_pole_alignment']].mean()
macro.to_csv(R/'alignment_paired_summary.csv',header=['mean_of_20_adjective_differences'])
sns.set_theme(style='whitegrid',context='paper',font_scale=1.2)
plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.color':'#E2E8EF','axes.titleweight':'semibold'})
methods={'Generated':'#0072B2','Edited':'#E66100'}
metrics=['Time-frequency spectrogram','Time-averaged spectrum','Spectrogram floor sensitivity (-60 dB)']
titles=['Spectrogram pattern\n−100 dB power floor','Time-averaged spectrum\n−100 dB power floor','Spectrogram pattern\n−60 dB floor sensitivity']
fig,axes=plt.subplots(1,3,figsize=(11,5.2),sharey=True,layout='constrained')
for ax,metric,title in zip(axes,metrics,titles):
 h=paired.loc[paired.metric.eq(metric)];ratios=h.edited_over_generated.to_numpy()
 for ratio in ratios:ax.plot([0,1],[1,ratio],color='#93A0AE',alpha=.55,lw=.9,zorder=1)
 ax.scatter(np.zeros(len(h)),np.ones(len(h)),color=methods['Generated'],s=22,zorder=2)
 ax.scatter(np.ones(len(h)),ratios,color=methods['Edited'],s=27,alpha=.8,zorder=3)
 mean=ratios.mean();ax.plot([0,1],[1,mean],color='#18212D',lw=2.7,zorder=4)
 ax.scatter([0,1],[1,mean],marker='D',s=65,color='#18212D',zorder=5)
 ax.axhline(1,color='.6',lw=.7,ls='--');ax.set(title=title,xticks=[0,1],xticklabels=['Generated','Edited'],xlim=(-.2,1.2))
 ax.text(.04,.96,f'Mean paired ratio: {mean:.2f}×\n{int((ratios>1).sum())}/20 adjectives above 1',transform=ax.transAxes,ha='left',va='top',fontsize=10)
axes[0].set_ylabel('Within-adjective diversity ratio\nGenerated = 1 separately for each adjective')
fig.suptitle('Acoustic variety · adjective-matched comparison',fontsize=15,fontweight='bold')
fig.legend(handles=[Line2D([],[],color='#93A0AE',lw=1,label='One matched adjective'),Line2D([],[],color='#18212D',marker='D',lw=2,label='Equal-weight mean of 20 adjective ratios')],loc='outside lower center',ncol=2,frameon=False,fontsize=10)
fig.savefig(R/'spectrogram_diversity_comparison.pdf',bbox_inches='tight');fig.savefig(R/'spectrogram_diversity_comparison.png',bbox_inches='tight',dpi=180);plt.close(fig)
# Each point is now a within-adjective contrast, not a pooled sound.
fig,ax=plt.subplots(figsize=(8.4,6.8),layout='constrained')
poles={'calm':'#0072B2','angry':'#E66100'}
for pole in ['calm','angry']:
 h=a.loc[a.pole.eq(pole)];ax.scatter(h.delta_own_prompt_cosine,h.delta_signed_pole_alignment,s=65,color=poles[pole],alpha=.85,label=pole.capitalize()+' adjectives')
ax.axhline(0,color='#657186',lw=1);ax.axvline(0,color='#657186',lw=1)
ax.scatter([macro.delta_own_prompt_cosine],[macro.delta_signed_pole_alignment],marker='D',s=140,color='#18212D',edgecolors='white',linewidths=1,zorder=6,label='Equal-weight mean of 20 paired differences')
ax.set(title='CLAP alignment · compare the same adjective first',xlabel='Edited − generated: adjective + footsteps alignment',ylabel='Edited − generated: intended-pole alignment')
ax.legend(loc='best',frameon=True,fontsize=10)
ax.text(.98,.02,'Each point = one adjective\nPositive difference favors editing',transform=ax.transAxes,ha='right',va='bottom',fontsize=10)
fig.savefig(R/'clap_alignment_combined.pdf',bbox_inches='tight');fig.savefig(R/'clap_alignment_combined.png',bbox_inches='tight',dpi=180);plt.close(fig)
notes='''# Adjective-matched comparison

This version supersedes the preceding spectrogram/comparison figures. The estimand is now explicitly a comparison within each adjective followed by an equal-weight average of the 20 comparisons. No source files, embeddings, feature settings or inclusion rules changed.

## Diversity

For adjective a, measure within-adjective pairwise spectrogram spread separately for generated sounds G_a and edited sounds E_a. Then compute R_a = E_a / G_a. The main summary is (1/20) sum_a R_a. It is NOT (mean E_a)/(mean G_a). Each thin line in the figure joins the generated baseline 1 to the edited ratio for the SAME adjective. The black line and diamonds show the equal-weight mean of the 20 paired ratios. Counts of adjectives above 1 are descriptive, not independent-trial significance tests.

The earlier raw within-adjective distances were already calculated separately for each adjective and regime. The correction here concerns comparing and normalizing each matched adjective BEFORE averaging, and making those pairs visible instead of a pooled projection. Exact raw distances remain in spectrogram_diversity_by_prompt.csv. Existing preprocessing and log-floor sensitivity definitions remain unchanged. A ratio of distances is not a universal perceptual-diversity effect size.

## Alignment with footsteps

For each adjective and regime, average that adjective's audio/text scores over its available recordings. Take edited minus generated for the SAME adjective, separately for (a) own adjective + footsteps cosine and (b) intended-pole margin using adjective + footsteps text prompts. Average each difference equally across the 20 adjectives. The plot shows 20 paired adjective differences; the dark diamond is their mean. No adjective-only text score or arbitrary combined alignment index is used. The upper-right quadrant means improvement in both criteria; the other quadrants retain trade-offs.

Because the original data contain equal counts within each regime's adjective conditions (160 generated and 236 edited per adjective), the previous pooled mean differences and the new adjective-balanced differences are numerically identical for alignment. That equality does not justify pooling when counts differ. The explicit two-stage calculation is now the implementation and export.

Edited source recordings and generation seeds remain different sampling units. Matching adjectives controls prompt composition, but does not make the audio sources paired or remove filtering/source-population differences. No seed is treated as a matched original recording. No adjective is removed based on its result.

## Results

'''+summary.to_string()+'\n\nMean paired alignment differences:\n'+macro.to_string()+'\n'
(R/'ADJECTIVE_MATCHED_COMPARISON.md').write_text(notes)
with zipfile.ZipFile(R/'spectrogram_and_alignment_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['spectrogram_diversity_comparison.pdf','clap_alignment_combined.pdf','ADJECTIVE_MATCHED_COMPARISON.md','spectrogram_paired_adjectives.csv','spectrogram_paired_summary.csv','alignment_paired_adjectives.csv','alignment_paired_summary.csv','spectrogram_settings.json']:z.write(R/name,name)
for name in ['spectrogram_diversity_comparison.pdf','clap_alignment_combined.pdf']:shutil.copy2(R/name,Path('thesis_results/vivid_revision/fig')/name)
print(summary.to_string());print(macro.to_string())
