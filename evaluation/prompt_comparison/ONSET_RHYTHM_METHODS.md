# Candidate onset timing diagnostic

This follows the initial RMS-energy analysis because that measure can be dominated by sustained background energy and slow fluctuations. A second representation targets abrupt spectral changes: 64 mel bands from a 32-ms Hann STFT / 10-ms hop; log-power differences over 20 ms are half-wave rectified, averaged across bands, smoothed by 10 ms, and normalized to each recording's maximum. Candidate events are peaks at least 200 ms apart, with height >=0.2 and prominence >=0.15 in that normalized envelope. The fixed log floor is 80 dB below each clip's peak mel power. These settings are applied to every clip; no adjective is selected based on outcome.

Candidate counts, median inter-onset intervals (IOI), and interval coefficient of variation are saved. Clips with fewer than three candidates have undefined median IOI/CV for this diagnostic; eligibility counts are reported. False detections, double impacts and missed soft footsteps are possible. These peaks must be validated against listening and envelope inspection before reporting cadence as footstep timing. The attached validation figure and example-path table support that check. No claim of generated rhythm collapse follows from unvalidated candidate detections.

The mellow raster displays a deterministic random 40 clips per regime (seed 42), sorted by candidate count and IOI. Histograms use every eligible mellow clip, with identical bins and normalization. Raw RMS/modulation diagnostics and their contrary observations remain available rather than being discarded.

   method pole adjective   n  n_with_3_candidates  median_count  mean_count  count_sd  median_IOI  between_clip_IOI_sd  median_within_clip_cv
   Edited calm    mellow 236                  195           7.5    8.487288  6.306013       0.590             0.490514               0.459860
Generated calm    mellow 160                  160          32.0   31.500000  6.095673       0.285             0.195897               0.275758

## Minimum-spacing sensitivity

 min_spacing_s    method  eligible  median_count  median_IOI   IOI_SD  IOI_IQR  median_cv
          0.12 Generated       160          47.0      0.2050 0.188751  0.06000   0.357549
          0.12    Edited       196           9.0      0.5700 0.473530  0.56500   0.519818
          0.16 Generated       160          36.0      0.2550 0.195947  0.04000   0.281308
          0.16    Edited       195           8.0      0.5800 0.503447  0.53000   0.469601
          0.20 Generated       160          32.0      0.2850 0.195897  0.06625   0.275758
          0.20    Edited       195           7.5      0.5900 0.490514  0.51500   0.459860
          0.24 Generated       160          28.0      0.3500 0.194446  0.09250   0.272648
          0.24    Edited       195           7.0      0.6250 0.474897  0.43500   0.454539
          0.30 Generated       160          21.5      0.4400 0.221662  0.08250   0.243050
          0.30    Edited       194           6.0      0.6675 0.448541  0.40500   0.435208

The generated median candidate interval moves from 0.205 s to 0.440 s as minimum spacing changes from 0.12 s to 0.30 s. This is substantial detector dependence: a narrower detected interval distribution is not yet proof of genuine rhythm collapse. The edited median interval changes less (0.570 to 0.668 s). Use mellow_rhythm_detection_review.ipynb to listen to the twelve fixed validation examples before interpreting candidates as footsteps. The notebook uses local original WAVs and cached features in the project; the ZIP does not contain those audio files or large caches.
