# Merged adjective clusters

Original embeddings are pooled, not the separately centered residuals used in the atlas. The shared 2D PCA and balanced display subset are those of the initial joint analysis (40 clips per adjective per regime). Both axes have identical limits. Full-space statistics use all 3,200 generated / 4,720 edited recordings. Each adjective has the same count within its regime, so this pooling gives equal adjective weights.

Total CLAP squared spread decomposes exactly into mean within-adjective variance plus variance of adjective centroids. Population denominators are used consistently. Pooled RMS radius is the square root of total variance and is not a projected radius. More overall spread can arise from more within-prompt diversity, larger differences between prompts, or both; it does not by itself demonstrate prompt alignment. Two-dimensional widths should not substitute for the full-space measurements.

   method    n  pooled_rms_radius  pooled_variance  within_adjective_variance  between_adjective_variance  between_fraction
   Edited 4720           0.668019         0.446249                   0.361889                    0.084360          0.189043
Generated 3200           0.724477         0.524867                   0.422464                    0.102404          0.195104
