# Listening showcase

A self-contained static website illustrating semantic editing and the three perceptual evaluation tasks, with an emphasis on calm–angry contrasts. All selected audio is bundled in `audio/`; visitors need no Python environment or dataset download.

Run locally from this directory:

```bash
python -m http.server 8080
```

Open http://localhost:8080. Use an HTTP server rather than opening `index.html` as a local file, because the page fetches `samples.json`.

GitHub Pages serves this directory at `/Audio-Concept-Sliders/demo/` using the repository's existing Pages configuration. See [selection.md](selection.md) for the selection procedure and limitations. The page does not record visitor answers.
