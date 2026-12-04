# Using this package inside Audio-Concept-Sliders

This folder was copied from the supplied `thesis_figures` package on 4 December 2026. Numerical inputs, code, manifest hashes and frozen assets are preserved. Imported text files use LF line endings for Git portability; binary assets and the compressed plotting tables are unchanged. The README is adapted only to point to this checkout and its documentation. `VALIDATION.json` retains the validation report supplied with the original package; it is not a newly generated experiment report.

## Standalone figure reproduction

From the repository root, use a plotting environment with the dependencies in this package:

```bash
python -m pip install -r thesis_figures/requirements.txt
python thesis_figures/reproduce.py --list
python thesis_figures/reproduce.py --check
python thesis_figures/reproduce.py --all
```

Outputs go to ignored `thesis_figures/output/`, keeping source figures and data unchanged. The default complete workflow uses the plotting-only JSON archive, redraws available figures and copies the frozen assets. It does not rerun AudioLDM2, CLAP or GMM fitting. LaTeX snippets are copied for use within a thesis rather than compiled here.

## Rebuild from the experiment data in this checkout

```bash
python thesis_figures/reproduce.py --group results --experiment-repo .
```

This optional route executes selected cells from the analysis notebooks and rebuilds evidence using the released database, metric exports and reviewed acoustic caches. It is distinct from simply replotting the supplied input tables. Fresh waveform measurement additionally needs `--remeasure-audio` and the original audio assets. See the main package README for requirements and scientific limits.

## Validation performed for this import

- All 42 manifest entries passed source-availability and frozen-asset checksums; the plotting archive checksum also passed.
- The complete standalone `--all` command completed using the supplied plotting tables.
- Representative output PDFs were rendered for visual inspection, including the exact Turchet grid and objective–subjective alignment. A contact sheet of all generated/supplied PDF outputs was checked as well.
- Plotting inputs use phase-local participant labels such as `U1`; direct Prolific identifiers, contact fields and free-text feedback are absent from the distributed plotting tables.

This import does not claim that all 42 figures were regenerated numerically: the manifest's `frozen_asset`, `display_reproduction` and `latex_source` distinctions remain explicit. Third-party screenshots and reproduced figures retain their original attribution/redistribution notices. The broader Chapter 6 illustrations do not release their underlying unpublished recordings.
