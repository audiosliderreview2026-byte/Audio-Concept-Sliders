# Turchet PK-controlled grid: current version

New sessions use `Turchet_baseline_pk_rebuilt_v2`. Historical original and
`Turchet_baseline_pk1p2_v1` files remain untouched for saved sessions and analysis.

The offline builder is `rebuild_turchet_grid.py`. It preserves all 768 existing
filenames (six categories × eight PK × eight H2H × two excerpts) as lookup aliases.
Each category now uses exactly one isolated event from its selected center
original. Different recording IDs in retained aliases do not identify different
waveforms in the rebuilt version: the manifest is authoritative provenance.
The template is 400 ms with 5 ms endpoint fades. Each 5 s excerpt contains
complete, equally spaced repetitions; the two excerpt labels use different
initial offsets. These are independently rendered listening excerpts, not cuts
from one continuously periodic 10 s waveform.

PK is the mean of per-event maxima from 20 ms Hann windows, hop 10 ms. The literal
paper equation is 20 log10(windowed mean square); conventional power-dB values
are also exported. One shared fixed digital offset maps all filename PK values
to achievable digital levels. There is no extra 1.2× factor. An absolute acoustic
SPL cannot be inferred without a calibrated playback chain.

The single global offset is constrained by -1 dBFS peak headroom and an RMS
ceiling 8 dB below the quietest of the first three calibration recordings.
This common attenuation preserves every relative PK setting. Per-file RMS
matching explicitly excludes all grid versions: equalizing them would erase
the intended intensity manipulation. Increasing cadence can raise whole-clip
RMS even while event PK remains constant; that is expected.

The written PCM is remeasured using detected events, without supplying the
synthesis schedule. The manifest records checksums, selected source events,
targets, detected features, errors, and calibration levels. The current build
has maximum PK error below 0.001 paper-scale units and maximum H2H error 2.01 ms.
This verifies the rendered targets against the selected metric, not absolute
physical SPL or general detector accuracy on arbitrary edited audio.

## Local rebuild and incremental deployment bundle

From the experiment repository root, using the analysis Python environment:

    python rebuild_turchet_grid.py
    python prepare_deployment.py --turchet-only

The second command refreshes an existing deployment bundle with the routing
code, documentation, preview JS, validated new grid, and manifest. It does not
rebuild other RMS audio or touch a database. The complete bundle builder also
copies the validated new assets. It uses no scientific libraries on the server.

From deployment_bundle, review and push only this update:

    git add turchet_levels.py rms_levels.py TURCHET_LEVELS.md static/js/common.js static/stimulis/segments_5s/Turchet_baseline_pk_rebuilt_v2
    git commit -m "Use validated eight-level PK-controlled Turchet grids"
    git push origin codex/pilot-deployment

On PythonAnywhere, with no conflicting local changes:

    cd ~/Perceptive-experiements
    workon perceptual-exp
    git pull --ff-only origin codex/pilot-deployment
    python turchet_levels.py

The final command verifies shipped asset hashes; it does not regenerate the
historical audio. Reload the web app. Keep historical audio folders and the
database in place. No database reset or migration is needed for this change.
New registrations use the rebuilt grid; existing study_controls snapshots keep
old paths. The intensity preview adds a clearly labelled rebuilt sweep.

## Analysis and model fitting

The phase 2 notebook measures both grid versions. Rebuilt verification plots
use a fixed, previously chosen offset to put digital PK on the nominal axis,
not a regression fitted to make the graph linear. Select TURCHET_DISPLAY_VERSION in the notebook setup; MODEL_GRID_VERSION follows
that selection, together with actual stored playback paths. Historical responses must
retain historical measurements. Collect new-version grid ratings before fitting
its perceptual model; synthetic target labels cannot substitute for those answers.
Existing review labels and H2H overrides for alpha edits are preserved.

---

# Historical 1.2× RMS-spacing method (superseded)

The following description is retained to interpret already-collected responses.
It is not the generator used for new sessions.

# Turchet intensity calibration

The Turchet baseline varies both footstep cadence (H2H) and intensity (PK). At a fixed cadence, the four PK settings should produce a clear progression in playback level. We want listeners to hear that progression at a fixed device volume so that ratings can reflect the intended intensity manipulation.

PK is the intensity setting encoded in the filename. WAV RMS in dBFS measures the digital level of the rendered clip, including the gaps between footsteps. The original WAVs follow the intended PK order at fixed source, cadence and excerpt, but the full sweep changes measured RMS by only 2.7–3.2 dB across the 192 matched groups. The filename settings span a much larger range. Sending the original signal to the player preserves the small change already present in the file.

The adjusted baseline uses the 1.2× spacing selected in the listening preview. For each source, cadence and five-second excerpt, the highest-PK WAV is the reference and is copied byte for byte. The target for each lower setting is calculated as

```
target RMS (dBFS) = reference RMS (dBFS) + 1.2 × (clip PK − reference PK)
gain (dB)        = target RMS (dBFS) − measured clip RMS (dBFS)
```

The generator applies that gain uniformly to the waveform. This keeps each clip’s timing and waveform shape, preserves the order and relative spacing of the PK settings, and makes the level differences more audible. All gains are attenuations, which avoids introducing clipping. In the preview group, the original RMS sweep spans 3.2 dB and the adjusted sweep spans 30.3 dB. The 1.2× factor sets the digital level contrast. Perceived loudness also depends on the signal, listening equipment, background noise and listener.

New sessions use the versioned WAVs whenever they are assigned a Turchet grid stimulus. The app records the actual playback path in the result. Previously registered sessions use their saved stimuli and historical results keep their original paths. Original reference clips and other editing methods retain their existing levels.

## Exact PK matching in the preview

Exact matching uses a factor of 1.0. It maps the **difference** between two filename PK settings to the same difference in **measured whole-clip RMS**. This lets the filename specify the spacing while the loudest WAV sets the absolute digital level.

For dress shoes on metal, the highest setting is PK 81.40 dB and its WAV measures −23.33 dBFS RMS. Take the next setting down, PK 72.99 dB.

1. The PK gap is 81.40 − 72.99 = 8.41 dB.
2. The target RMS is −23.33 − 8.41 = −31.74 dBFS.
3. The existing WAV measures −24.28 dBFS RMS, so the required gain is −31.74 − (−24.28) = −7.46 dB.
4. Convert that gain to a sample multiplier using `10^(gain / 20)`. Here that gives about 0.424. Multiply every sample in the WAV by 0.424 and write the result.

Peak level and RMS both decrease by 7.46 dB for this clip. The matching criterion is the RMS gap between WAVs. Each example in the preview plays the original sweep and the exact PK-matched sweep.

