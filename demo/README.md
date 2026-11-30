# Listening showcase

**Share one link:** https://audiosliderreview2026-byte.github.io/Audio-Concept-Sliders/demo/

The landing page combines:

- 16 phase-2 source examples across four categories, with every available edit within −10 ≤ alpha ≤ +10 and a matched original (25–29 edits each).
- 16 examples each for the phase-1 naturalness/artefact task and phase-3 preservation task, with selectable versions.
- The integrated recording browser: slider edits, study originals, prompt-edited training data, neutral training originals and the rebuilt Turchet grid. Filters, ranking, original comparisons and audio downloads all work directly on the landing page.

The existing visual design and separate `library.html` route remain available. Only one player can sound at a time. Nothing is recorded from visitors. See [selection.md](selection.md) for selection rules, rating support and limitations.

## Local preview

From the repository root:

```bash
python demo/fetch_library.py
python -m http.server 8080 --directory demo
```

Open http://localhost:8080. Use an HTTP server because the page fetches JSON manifests. Playback files are fetched individually when played, not all at page load. The verified lossless bundle is downloaded once for local use and is ignored by Git.

GitHub Pages publishes the same static files through `.github/workflows/pages.yml`, fetching the existing media release automatically. No Python server or user database is deployed to the website.

## Rebuild featured examples

With the current public library manifest and media:

```bash
python demo/build_demo.py
```

This uses aggregate library ratings and NumPy/soundfile to write `samples.json`. Each phase selects four sources per family; all available moderate-alpha variants are then retained. No private data or participant IDs are needed.

## Rebuild the full library

```bash
python scripts/fetch_assets.py --group app_audio training_audio
python scripts/prepare_data.py
python demo/build_library.py
python demo/build_demo.py
```

The library metadata includes only aggregate exact-clip/pair main-study ratings. Its ranking notes expose small counts and support tiers. Lossless FLAC preserves source samples, with no normalization or resampling. Rebuilding after an audio change requires publishing a matching new media release and updating `library-assets.json`; never point changed metadata at mismatched media. The media bundle remains in a GitHub release rather than normal Git history.
