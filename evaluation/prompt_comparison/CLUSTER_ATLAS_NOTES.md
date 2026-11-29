# Alternative CLAP presentation

## Cluster atlas

The 40 groups are defined by the known adjective folders, not discovered by an unsupervised clustering algorithm. There are 20 generated and 20 edited groups. Calm adjectives occupy the left pair of columns; angry adjectives the right pair. Every group is centered on its OWN 512-dimensional mean before a SHARED PCA is fitted with equal method/adjective support (160 per group). This removes differences between group centroids from the dispersion comparison. Every miniature uses identical axes and 80 reproducibly sampled points (seed 42). No size-normalization of individual clouds is performed.

R512 is sqrt(sum ||embedding - group mean||² / (n-1)), calculated using every available unit-normalized audio embedding, not only the displayed points. It is a dimensionless full-space RMS radius (sample covariance trace square root); its square equals mean pairwise cosine distance for unit vectors. It is not the radius of the projected 2D cloud. CLAP-space dispersion remains a proxy, not perceptual variety. The companion size plot directly compares these full-space values adjective by adjective, without relying on projection geometry.

## Alignment

Top: for each recording, CLAP preference is determined by comparing its mean similarity to ten calm adjective+footsteps texts versus ten angry adjective+footsteps texts. Each adjective's fraction preferring calm/angry is computed first; fractions are then equally averaged over the ten adjectives of the requested pole. These are CLAP preferences, not human labels or probabilities calibrated by CLAP. Rows sum to 100%.

Bottom: exact own-adjective+footsteps cosine is averaged within adjective and regime, then equally over calm adjectives, angry adjectives, and all 20. This retains the exact-prompt comparison rather than replacing it with a more favorable pole score. A regime that favors angry descriptions regardless of the requested pole will have similar rows. A successful controllable response would be more diagonal. No adjectives or samples are removed on the basis of outcome.

The edited and generated source populations remain different and the edited collection was already filtered. Comparisons describe these datasets rather than proving a causal editing advantage. All measurements use the previously cached CLAP checkpoint, preprocessing and 7,920 non-neutral WAVs. No new CLAP scoring was necessary.

## Full-space sizes by pole

method  Generated    Edited  Edited/Generated
pole                                         
angry    0.688330  0.596971          0.867274
calm     0.610428  0.606460          0.993500

## CLAP responses

   method requested_pole  prefers_calm  prefers_angry
Generated           calm      0.055625       0.944375
Generated          angry      0.103750       0.896250
   Edited           calm      0.292373       0.707627
   Edited          angry      0.172458       0.827542
