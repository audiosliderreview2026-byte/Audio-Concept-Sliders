# Demo selection and interpretation

The single public entry point is [the listening showcase](https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/). The full recording browser is built into that same page, below the three task illustrations. Its separate `library.html` URL remains available for existing links.

## Featured recordings

Each phase presents **16 source/excerpt examples**, four in each category: Walker2 diverse, Walker2 shared, Youtube isolated, and Youtube with background. Each example retains **every available edit with |alpha| ≤ 10**, plus its matched original. There are 25–29 edited settings per example in this snapshot. A source can appear in more than one phase. The 48 phase examples are not 48 independent source recordings.

Selection is deterministic in `build_demo.py`, using only aggregate completed-session ratings already published in `library.json`. Practice, catch/repeated trials, internal tests, participant identifiers and free-text feedback do not enter this manifest.

Within each family, source/excerpt groups are ranked as follows:

- **Phase 2:** average emotion shift over positive alphas minus the average shift over negative alphas. Both sides need at least three ratings in total, with the negative-side average below zero and the positive-side average above zero. Groups are ordered by that contrast, retaining at most one excerpt per source within a category.
- **Phase 1:** mean naturalness minus mean artefacts, requiring at least three naturalness ratings across the source/excerpt's edits.
- **Phase 3:** average of mean ground and mean walker preservation, requiring at least three ratings of each across the source/excerpt's edits. Background scores are not required, since many sources contain no background.

Source-level means weight each available exact-clip mean by its rating count. Four sources per family are selected independently for each phase. The phase-1 and phase-3 illustrations initially use a rated edit nearest |alpha| = 3; this is not a search for the highest single-clip score. Visitors can then select any of the available settings, including the original in phase 1. Phase 3 always compares an edit with its original.

These choices deliberately highlight useful cases. They are **not** representative sampling, a test of monotonic control, an estimate of typical effect size, or evidence of superiority. Keeping all moderate-alpha settings makes counterexamples and unrated variants within the selected sources accessible too. The full library provides broader exploration; the evaluation notebooks provide the analyses.

## Reading the controls and ratings

The original is an unedited reference, **not** a generated alpha-zero reconstruction. Slider stops are equally spaced sample selectors, not proportional numerical alpha distances. Alpha chips and menus display actual coefficients, rounded to two decimals for readability. No audio is synthesized or interpolated in the browser.

Emotion differences use paired 0–100 calm/relaxed/quiet to angry/aggressive/violent ratings, resolved into **edit minus original** regardless of presentation order. The mean and count concern that exact five-second pair. A single rating is explicitly labelled; it is not listener consensus. Missing ratings are unavailable, not zero. Even a featured source can have an individual edit whose observed direction disagrees with the intended direction.

The task sections are simplified illustrations. The actual study additionally has audibility, footstep and background gates, calibration, practice, breaks and attention checks. Visitors' illustrative slider positions are not submitted, stored or analyzed. There are no analytics or third-party font requests.

## Audio provenance and rebuilding

All featured clips use the existing library's lossless FLAC playback files. Decoded PCM is identical to the corresponding study WAVs, including the saved RMS matching. There is no added normalization, resampling, gain manipulation or regenerated audio. Full training recordings in the browser retain their separate training-source levels.

From the repository root, with the current `library.json`:

```bash
python demo/fetch_library.py
python demo/build_demo.py
```

Rebuilding the small showcase manifest needs NumPy and soundfile (included in the analysis environment), but no private database. `samples.json` contains public aggregate scores, exact library recording IDs, relative audio URLs, coefficients and waveform envelopes. Existing media need not be re-uploaded when only the featured selection changes.
