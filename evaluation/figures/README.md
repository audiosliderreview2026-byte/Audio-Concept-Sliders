# Figure reproduction

The current PDF snapshot is in [`../../figures`](../../figures). Scripts under `scripts/` collect the three subjective notebooks, read objective exports, rebuild model summaries and draw the figures. Earlier layout iterations are retained under `archive/`.

```bash
python -m pip install -r requirements-analysis.txt
python scripts/prepare_data.py
python scripts/fetch_assets.py --group app_audio study_audio_10s
python scripts/reproduce_figures.py
```

Outputs go to `evaluation/figures/output/fig/` with supporting tables alongside. Participant-level temporary objects are written only to ignored `.work/`. The shipped PDFs are a frozen figure snapshot; rerunning can change coverage if data, review decisions or library versions change. `docs/file_migration.json` records source filenames. Legacy scripts include thesis-specific layout/text tasks; the launcher uses the latest pipeline.

## Standalone thesis package

For the supplied thesis-wide figure collection, including schematics, LaTeX snippets, plotting-only inputs and frozen assets, use [`../../thesis_figures`](../../thesis_figures/README.md). It inventories 42 thesis figures and can run without the experiment database. This original analysis-driven pipeline remains available for rebuilding the later experimental figures from notebooks and metric exports.
