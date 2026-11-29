from pathlib import Path
import re
out=Path('thesis_results/vivid_revision');s=(out/'source_latest_chapter.tex').read_text()
def figure(file,caption,label):return '\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth,height=.74\\textheight,keepaspectratio]{fig/'+file+'.pdf}\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{figure}'
def replace_fig(label,replacement):
 global s
 pattern=r'\\begin\{figure\}.*?\\end\{figure\}'
 blocks=list(re.finditer(pattern,s,flags=re.S));match=next(m for m in blocks if '\\label{'+label+'}' in m.group());s=s[:match.start()]+replacement+s[match.end():]
s=s.replace('Figure~\\ref{fig:results_phase2} shows the alpha trajectories alongside the observed Turchet grid.', 'Figure~\\ref{fig:results_phase2} shows the alpha trajectories, while Figure~\\ref{fig:results_turchet_grid} presents the observed Turchet grid separately.')
replace_fig('fig:results_phase2',figure('phase2_emotion',r'Phase~2 emotional judgments for alpha edits. Points are participant-balanced quantile summaries of edit-minus-original emotional ratings, with connected summaries and pointwise participant-bootstrap intervals. Positive differences indicate an angrier target than reference. Bins use observations within $|\alpha|\leq20$; the axes are framed at $-15\leq\alpha\leq15$. This framing does not change the underlying ratings, bin membership or reported correlations.','fig:results_phase2')+'\n\n'+figure('phase2_turchet_grid',r'Emotional judgments on the exact rebuilt $8\times8$ Turchet grid, pooled across six sources and restricted to the 29 participants who heard this version. Each cell gives a participant-balanced mean target-minus-reference rating and its trial count. The diverging color scale is centered on zero and spans $-25$ to $+25$ rating points to resolve the observed cell means; individual differences remain bounded by the questionnaire scale of $-100$ to $+100$. Grid indices retain each source\textquotesingle s ordered settings, rather than common physical PK or H2H values across sources. Larger H2H means slower stepping.','fig:results_turchet_grid'))
s=s.replace('The Turchet heatmap shows','The Turchet heatmap in Figure~\\ref{fig:results_turchet_grid} shows')
s=s.replace('The slider trajectories and the Turchet grid provide complementary evidence about learned editing and explicit acoustic manipulation (Figure~\\ref{fig:results_phase2}).', 'The slider trajectories and the separately displayed Turchet grid provide complementary evidence about learned editing and explicit acoustic manipulation (Figures~\\ref{fig:results_phase2} and~\\ref{fig:results_turchet_grid}).')
s=s.replace('The main coefficient plots emphasize $-20\\leq\\alpha\\leq20$ to make the densely sampled region legible.',r'Most main coefficient plots are framed at $-15\leq\alpha\leq15$ to make the supported trajectories larger and more legible. Their quantile summaries continue to use observations within $|\alpha|\leq20$, and statistics retain their stated analysis ranges. The matched center-edit decomposition retains its explicit $|\alpha|\leq10$ restriction; acoustic feature panels retain their labeled bounds.')
s=s.replace('participant-bootstrap intervals cover $|\\alpha|\\leq20$.',r'participant-bootstrap intervals summarize $|\alpha|\leq20$, shown on axes framed at $-15\leq\alpha\leq15$.')
s=s.replace('Left: adjective-only CLAP angry-minus-calm change. Right: the same contrast', 'Top: adjective-only CLAP angry-minus-calm change. Bottom: the same contrast')
s=s.replace('Left: one median per source, comparing original-to-forward and original-to-reverse CLAP cosine similarity.', 'Top: one median per source, comparing original-to-forward and original-to-reverse CLAP cosine similarity; axes are tightened to the observed source medians with padding.')
s=s.replace('Right: source-balanced quantile summaries of reverse-minus-forward similarity, restricted to $|\\alpha|\\leq20$;', 'Bottom: source-balanced quantile summaries of reverse-minus-forward similarity, computed within $|\\alpha|\\leq20$ and displayed over $-15\\leq\\alpha\\leq15$;')
s=s.replace('Phase~3 preservation judgments within $|\\alpha|\\leq20$.',r'Phase~3 preservation judgments in vertically stacked panels: ground, walker and background from top to bottom. Summaries use $|\alpha|\leq20$ and axes are framed at $-15\leq\alpha\leq15$.')
s=s.replace('A: observed emotional change, grid-model prediction, and their residual', 'Top: observed emotional change, grid-model prediction, and their residual')
s=s.replace('B: one mean residual per rated WAV', 'Bottom: one mean residual per rated WAV')
s=s.replace('A: held-out-coordinate predictions versus observed rating changes;', 'Top: held-out-coordinate predictions versus observed rating changes;')
s=s.replace('B: individual eligible alpha-edit ratings minus predictions', 'Bottom: individual eligible alpha-edit ratings minus predictions')
s=s.replace('Figure~\\ref{fig:results_metric_alignment} presents selected pointwise associations', 'Figures~\\ref{fig:results_metric_alignment}--\\ref{fig:results_metric_alignment_phase3} present selected pointwise associations in separate phase-specific figures')
replace_fig('fig:results_metric_alignment','\n\n'.join([
figure('objective_subjective_alignment_phase1',r'Phase~1 pointwise objective--perceptual associations. Top: naturalness against GMM log likelihood. Bottom: recording artefacts against the same objective score. Each point is one available main-trial judgment, colored by sound family; originals and edits are included. Ten-second objective metrics are shared by the two five-second excerpts. Counts and Spearman coefficients describe the matched observations, with repeated participants and stimuli retained.','fig:results_metric_alignment'),
figure('objective_subjective_alignment_phase2',r'Phase~2 pointwise objective--perceptual associations. Top: target emotion against adjective-only CLAP angry-minus-calm score. Bottom: target-minus-reference emotion against the corresponding CLAP contrast change, available only for semantic edits. The absolute-score panel includes exactly matched historical Turchet playback files; rebuilt-grid files lack exact objective matches in the current export. Each point is an available rating, not an independent source replication.','fig:results_metric_alignment_phase2'),
figure('objective_subjective_alignment_phase3',r'Phase~3 pointwise objective--perceptual associations. Top: same-walker judgment. Bottom: same-background judgment. The objective score is original-to-forward CLAP cosine similarity, not reverse recovery. Each point is a conditionally available main-trial rating. Full ten-second metrics are shared by five-second excerpts. The two outcomes have different gated subsets, as indicated by their sample sizes.','fig:results_metric_alignment_phase3')]))
s=s.replace('\\clearpage % Keep the large alignment figure within its own results section.','\\clearpage % Keep the three phase-specific alignment figures in this section.')
# Constrain tall stacked figures so their captions fit on a thesis page.
s=re.sub(r'\\includegraphics\[width=(?:\.96)?\\linewidth\]',r'\\includegraphics[width=\\linewidth,height=.74\\textheight,keepaspectratio]',s)
s=s.replace('First Results chapter','Results chapter')
s=s.replace('Perceived preservation of ground, walker, and background within $|\\alpha|\\leq20$.', 'Perceived preservation of ground, walker, and background, stacked from top to bottom. Summaries use $|\\alpha|\\leq20$; axes are framed at $-15\\leq\\alpha\\leq15$.')
s=s.replace('Within the displayed range, the pooled descriptive correlations', 'Within the analysis range $|\\alpha|\\leq20$, the pooled descriptive correlations')
s=s.replace('(Figure~\\ref{fig:results_metric_alignment} and Table~\\ref{tab:results_metric_alignment})', '(Figures~\\ref{fig:results_metric_alignment}--\\ref{fig:results_metric_alignment_phase3} and Table~\\ref{tab:results_metric_alignment})')
s=s.replace('The source-relative contrast tests the displacement from the original', 'The source-relative contrast tests the displacement from the original')
# Keep the revised chapter structure; explain visual conventions once after sample coverage.
marker='\\subsection{Recorded session durations}'
conventions=r"""
\paragraph{}
For presentation, most main alpha axes are framed at $-15\leq\alpha\leq15$, while their summary bins continue to use $|\alpha|\leq20$ and numerical statistics retain the ranges explicitly stated below. These are axis limits, not new exclusions. Source-level objective summaries use medians within sources then across sources; subjective summaries average within participants then across participants. Equal-frequency bins retain tied coefficients together and use the largest supported partition, up to twenty-four objective or ten subjective bins, subject to observation and independent-unit support. Connected summaries expose the available support; shaded intervals are pointwise 95\% percentile intervals from 1,000 within-bin participant or source resamples, not simultaneous or fully hierarchical uncertainty bands. Full-range displays and the comparison with smoothing splines remain in the presentation audit. Stronger colors and the separately scaled heatmap change visual contrast without changing observations or estimates.

"""
assert marker in s
s=s.replace(marker,conventions+marker)
s='% Figure presentation revised 24 November 2026; numerical evidence unchanged from 23 November.\n'+s
s=s.replace(r'\textquotesingle s',"'s")
(out/'results_draft.tex').write_text(s)
# Update separate plotting audit with matching framing and palette notes.
a=(Path('thesis_results/presentation_audit.tex')).read_text().replace('23 November 2026','24 November 2026')
a=a.replace('The main figures focus on $|\\alpha|\\leq20$ because most coefficients and reliable bin centers lie there.',r'Main quantile summaries use $|\alpha|\leq20$; most main axes now focus on $|\alpha|\leq15$ for readability. This changes framing, not inclusion or bin membership.')
a=a.replace('The shaded vertical region identifies the main display window;',r'The shaded vertical region identifies the $|\alpha|\leq20$ summary window;')
(out/'presentation_audit.tex').write_text(a)
print('Updated captions, framing explanation and all split-figure references.')
