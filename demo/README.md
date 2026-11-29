# Listening showcase

A self-contained static website illustrating semantic editing and the three perceptual evaluation tasks, with an emphasis on calm–angry contrasts. All selected audio is bundled in `audio/`; visitors need no Python environment or dataset download.

Run locally from this directory:

```bash
python -m http.server 8080
```

Open http://localhost:8080. Use an HTTP server rather than opening `index.html` as a local file, because the page fetches `samples.json`.

GitHub Pages serves this directory at `/Audio-Concept-Sliders/demo/` using the repository's existing Pages configuration. See [selection.md](selection.md) for the selection procedure and limitations. The page does not record visitor answers.

## Sound library

`library.html` browses moderate-alpha slider outputs, study originals, prompt-edited training inputs and neutral training originals, and the rebuilt Turchet grid. All audio uses lossless FLAC with decoded PCM checked against its source WAV. The page filters metadata locally and only loads audio when requested. Main-study ratings are aggregated per exact clip/pair; no participant-level fields enter the library manifest.

For local playback, first run `python demo/fetch_library.py` from the repository root to fetch the verified audio archive. The GitHub Pages workflow does this automatically and publishes only website files, keeping research code/data out of the site artifact. The media bundle stays in a GitHub release rather than normal Git history.

To rebuild metadata and lossless media from the study/training assets:

```bash
python scripts/fetch_assets.py --group app_audio training_audio
python scripts/prepare_data.py
python demo/build_library.py
```

Rebuilding after a data change requires packaging and publishing the corresponding new library-audio release and updating `library-assets.json` before deployment; never point a changed manifest at mismatched media. `library.json` states collection counts and the alpha cap. The library's ranking notes explain support tiers and each score.
