# Temporal variety rather than timbral variety

The hypothesis is that prompt generation changes texture while repeating similar event timing across seeds. These analyses specifically inspect slow temporal energy patterns; they do not use CLAP.

All supplied 10-second clips are measured. The waveform DC mean is removed, non-overlapping 10-ms RMS frames are formed, and the envelope is smoothed with a 20-ms Gaussian. Mean-subtracted envelope power is measured with a Hann periodogram from 0.5 to 5 Hz (true 0.1-Hz bin spacing). Power is normalized to sum to one in that band. This representation is invariant to global gain and relatively insensitive to the starting phase. It retains repetition-rate and harmonic structure, though timbre and envelope shape can still affect it.

Within each adjective and regime, spectral-pattern variety is mean pairwise squared Hellinger distance, computed exactly from the square-root normalized spectra. Rate variation is the across-clip standard deviation of the strongest modulation frequency in the same fixed band. These are energy-modulation rates, NOT validated footstep counts or exact H2H. Harmonics, double impacts and backgrounds can move the spectral maximum. Envelope CV and spectral peak concentration are exported for diagnostics; no file is excluded on these quantities. Between-adjective differences do not enter a within-adjective diversity score.

The mellow figure uses 80 deterministic random clips per method for displays (seed 42), sorted by dominant modulation frequency for legibility. RMS envelopes are scaled individually by their 99th percentile; spectral heatmaps by each spectrum's peak, with identical scales for both methods. Histograms and statistics use all mellow recordings. Histograms share bins and normalization; differing sample sizes do not set bar heights. The 20-adjective figure reports both regimes for every adjective, including any that disagree with the expected pattern.

This is a temporal-diversity diagnostic rather than proof of literal reuse of the same rhythm. Listening and review of detected onset times remain needed to interpret cadence, especially where clips contain weak/non-footstep events. The source-recording versus random-seed and pre-filtering differences between these datasets remain.

## Mellow results

   method pole adjective   n  modulation_diversity  dominant_rate_sd  dominant_rate_iqr  median_dominant_rate  mean_envelope_cv  mean_peak_concentration  start_aligned_envelope_diversity
   Edited calm    mellow 236              0.209915          0.612248                0.5                   0.6          1.881522                 0.208777                          0.919746
Generated calm    mellow 160              0.228774          1.034232                0.9                   0.9          0.360721                 0.142116                          0.998905

## Equal-adjective ratio summaries

modulation_diversity_ratio                0.902634
dominant_rate_sd_ratio                    0.883931
start_aligned_envelope_diversity_ratio    1.024339
