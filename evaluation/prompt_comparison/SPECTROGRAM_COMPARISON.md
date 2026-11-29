**Superseded by ADJECTIVE_MATCHED_COMPARISON.md. Current PDFs use within-adjective contrasts followed by equal-weight averaging; numeric summaries below describe the earlier aggregation.**

# Spectrogram variety and combined CLAP alignment

These figures compare the same two datasets without a new score-based exclusion. All 7,920 target-condition recordings enter numerical summaries. The same deterministic, balanced 800-per-method subset is used for scatter displays. Exact methods, prompts and CLAP revision remain in settings.json and the earlier README.

## Acoustic diversity

Audio is normalized to unit RMS to remove pure gain differences. A 32-ms Hann STFT at 10-ms hop feeds 64 Slaney-normalized mel bands (50–7,600 Hz). Power is pooled into 100 time bins per 10-second clip, converted to dB with a fixed floor of 1e-10, and flattened. The primary distance is the RMS of all distinct pairwise per-coordinate Euclidean distances within each adjective condition, calculated exactly from summed squared deviations. The third displayed comparison repeats the spectrogram-pattern calculation at a higher -60 dB floor to expose sensitivity to low-power bins. The second metric uses the time-averaged mel-power spectrum before conversion to dB; it is less sensitive to when footsteps occur. Neither is a validated measure of perceptual variety or quality. There is no search over representations to choose a favorable outcome.

Top panels share a PCA fitted to the same balanced plotted subset, with identical limits; PCA is only a visualization. Bottom markers show all 20 prompt-conditioned distances and their equal-prompt means, normalized separately for each metric to the generated-set mean. A larger value indicates more variation under the stated representation. The metrics are not interchangeable, and the ratio is not a perceptual effect size. Projection separation between methods is not itself evidence of greater within-method diversity.

## Combined alignment

One plot replaces the three separate alignment displays. Horizontal position is cosine similarity to each recording's own adjective followed by footsteps. Vertical position is mean similarity to the ten intended-pole adjective-plus-footsteps prompts minus the mean similarity to the ten opposite-pole prompts. Higher and farther right indicate stronger alignment on those distinct criteria. No arbitrary average of the two scores is made. The adjective-only result is omitted here because the requested comparison includes footsteps; it remains in the existing score tables. Large diamonds use every recording, not the plotted subset. The dashed line is zero pole preference; exact numeric ticks are hidden for this illustrative view.

## Design limits

Editing varies source recordings while generation varies seeds; the edited collection is already filtered. Differences characterize these supplied datasets, not an isolated causal effect of editing. Spectrogram pattern distances can reflect event timing, spectral content and processing artefacts; RMS normalization removes level only. The size of the spectrogram-pattern difference is strongly floor-dependent (approximately 2.01 at -100 dB, 1.67 at -80 dB, 1.05 at -60 dB); it must not be read as a universal perceptual diversity increase. CLAP alignment remains mixed: edited recordings have a higher mean intended-pole margin but slightly lower full adjective-plus-footsteps alignment. The combined plot preserves that trade-off.

## Results

method                                     Edited  Generated  Edited / Generated
metric                                                                          
Spectrogram floor sensitivity (-60 dB)  10.439045   9.906485            1.053759
Time-averaged spectrum                  15.398198   8.123454            1.895524
Time-frequency spectrogram              22.788750  11.354688            2.006990

   method    n  mean_prompt_alignment  mean_pole_alignment
Generated 3200               0.112250            -0.003378
   Edited 4720               0.106201             0.011379
