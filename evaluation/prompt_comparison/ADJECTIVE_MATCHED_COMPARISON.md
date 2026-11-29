# Adjective-matched comparison

This version supersedes the preceding spectrogram/comparison figures. The estimand is now explicitly a comparison within each adjective followed by an equal-weight average of the 20 comparisons. No source files, embeddings, feature settings or inclusion rules changed.

## Diversity

For adjective a, measure within-adjective pairwise spectrogram spread separately for generated sounds G_a and edited sounds E_a. Then compute R_a = E_a / G_a. The main summary is (1/20) sum_a R_a. It is NOT (mean E_a)/(mean G_a). Each thin line in the figure joins the generated baseline 1 to the edited ratio for the SAME adjective. The black line and diamonds show the equal-weight mean of the 20 paired ratios. Counts of adjectives above 1 are descriptive, not independent-trial significance tests.

The earlier raw within-adjective distances were already calculated separately for each adjective and regime. The correction here concerns comparing and normalizing each matched adjective BEFORE averaging, and making those pairs visible instead of a pooled projection. Exact raw distances remain in spectrogram_diversity_by_prompt.csv. Existing preprocessing and log-floor sensitivity definitions remain unchanged. A ratio of distances is not a universal perceptual-diversity effect size.

## Alignment with footsteps

For each adjective and regime, average that adjective's audio/text scores over its available recordings. Take edited minus generated for the SAME adjective, separately for (a) own adjective + footsteps cosine and (b) intended-pole margin using adjective + footsteps text prompts. Average each difference equally across the 20 adjectives. The plot shows 20 paired adjective differences; the dark diamond is their mean. No adjective-only text score or arbitrary combined alignment index is used. The upper-right quadrant means improvement in both criteria; the other quadrants retain trade-offs.

Because the original data contain equal counts within each regime's adjective conditions (160 generated and 236 edited per adjective), the previous pooled mean differences and the new adjective-balanced differences are numerically identical for alignment. That equality does not justify pooling when counts differ. The explicit two-stage calculation is now the implementation and export.

Edited source recordings and generation seeds remain different sampling units. Matching adjectives controls prompt composition, but does not make the audio sources paired or remove filtering/source-population differences. No seed is treated as a matched original recording. No adjective is removed based on its result.

## Results

                                        n_adjectives  mean_paired_ratio  median_paired_ratio  mean_paired_difference_db  adjectives_edited_more_diverse
metric                                                                                                                                                 
Spectrogram floor sensitivity (-60 dB)            20           1.060072             1.056429                   0.532560                              14
Time-averaged spectrum                            20           1.953275             1.989565                   7.274744                              20
Time-frequency spectrogram                        20           2.027536             2.063415                  11.434062                              20

Mean paired alignment differences:
delta_own_prompt_cosine       -0.006049
delta_signed_pole_alignment    0.014757
