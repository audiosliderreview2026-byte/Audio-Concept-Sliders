# Packaging validation

Validation performed while consolidating the repository:

- All app persistence/server-control unit tests: **29 passed** using temporary databases.
- All three Flask participant-registration flows initialized with the packaged assets: **234**, **190** and **180** main trials.
- Primary subjective notebook loading, quality checks, timings and objective matching ran successfully for all three phases; see `docs/analysis_validation.json`.
- Main adjective-training and both three-domain CLI help commands imported successfully.
- All retained Python sources were syntax-checked; incidental stray characters and one unterminated literal in older scripts were corrected.
- Notebook outputs/execution state were cleared. Original cell ordering is preserved for the figure extraction scripts.
- The latest figure pipeline was exercised through all stages; its PDF outputs were refreshed from the shared snapshot.
- Published PDFs were scanned for original participant identifiers and collected feedback text.
- Audio archives have per-archive SHA-256 checksums and normalized archive ownership metadata.
- The response export is checked against the raw snapshot for non-feedback trial-count fidelity, direct-identifier leakage and collected feedback text. Aggregate results are in `data/subjective/export_audit.json`.

These checks do not constitute a new GPU-training run or a new listening experiment. The original deployed app repository and live server were not modified.
