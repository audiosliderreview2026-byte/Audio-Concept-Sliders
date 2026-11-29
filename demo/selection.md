# Demo selection and interpretation

This public showcase uses exact five-second, RMS-matched study WAVs. No extra normalization, gain manipulation, interpolation or regenerated audio is used.

The main examples were chosen from completed phase-2 sessions after excluding marked internal test accounts. Only audible pairs with available emotional ratings contribute. Ratings are resolved into **edit minus its paired original**, regardless of A/B display order, and averaged for each exact source, temporal half and alpha.

The showcased subset deliberately highlights successful contrasts. Each selected edited WAV has at least two listeners (two to four in this snapshot), has |alpha| below 12, and has a mean emotional change in the expected direction. Several settings are selected from each source to illustrate both directions. The source/alpha choices are explicit in `build_demo.py`. Many other alpha settings and sources do not follow the same pattern; these selections cannot establish typical effect size, monotonicity or superiority. The complete analyses remain in the evaluation notebooks.

The original stop plays the unprocessed reference, not a generated alpha-zero reconstruction. Stops are equally spaced *sample selectors*, not a linear numerical alpha axis. Every stop displays its actual coefficient. No synthetic intermediate results are implied.

Emotion differences use the 0–100 calm/relaxed/quiet to angry/aggressive/violent ratings. A mean shift of +20 means that the edited clip was rated 20 points higher than the original within those paired judgments, on average. Sample sizes are small; these averages are descriptive. No confidence or significance claim is made.

The phase-1 section illustrates the naturalness and artefact questions using a main-showcase edit. It does not present that clip as an independently confirmed phase-1 success. The phase-3 source is selected using source-level mean preservation over at least four eligible moderate-alpha trials, then an example near |alpha|=3 is used. No individual preservation rating is published. Both sections are simplified task illustrations; the actual experiment has audibility/footstep/background gates, calibration, practice and checks.

Visitors can listen and move illustrative sliders. Nothing is submitted, stored or analyzed. There are no analytics or third-party font requests.

## Rebuild

```bash
python scripts/prepare_data.py
python scripts/fetch_assets.py --group app_audio
python demo/build_demo.py
```

See `samples.json` for selected alpha values, aggregate means/counts, original playback paths, SHA-256 hashes and waveform envelopes. No participant IDs or free-text responses are used in the public demo files.
