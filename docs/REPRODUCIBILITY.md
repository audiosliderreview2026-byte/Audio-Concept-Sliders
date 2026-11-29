# Reproduction notes

This repository packages the research state on 29 November 2026. It preserves existing implementation choices rather than replacing them with a new experiment.

- Main trial counts in the primary analysis are 234 (phase 1), 190 (phase 2) and 180 (phase 3), excluding calibration, practice, checks and the final repeat.
- Participant slot IDs are independent by phase. Stored validity and deployment allocation controls are distinct from analysis inclusion rules.
- Ten-second source recordings are split into 0–5 s and 5–10 s excerpts. The supplied precomputed orders cover slots 1–512.
- The app retains its RMS-matching policy, original/reference routing and calibrated/rebuilt Turchet playback versions. See the app level-treatment documents and manifests. Rebuilt and legacy grids are different waveforms and must be analyzed against the version actually heard.
- Timing is saved at both screen/interaction and server levels. Client response duration, total session duration and server elapsed trial duration are different quantities.
- Conditional questionnaire gates, spoken-digit checks, fixed practice examples and repeated trials are implemented in `app/static/js/` and server controls. Exact current instructions remain in the source.
- Subjective alpha curves use supported equal-frequency summaries; Turchet maps use the exact 8×8 coordinates. Participant/source balancing and intervals are specified in each notebook/figure script.
- Objective scores may describe a ten-second recording shared by two five-second listening excerpts. Missing metric matches and incomplete reverse renders remain explicit.
- Archived notebooks/scripts document earlier experiments and are not all supported launchers. `docs/file_migration.json` maps the original source names to this layout.
- Python dependency ranges and the training pins are environment recipes, not a bit-for-bit lockfile. GPU training, backbone downloads and complete objective metric recomputation require substantial additional compute and were not rerun for packaging.

The previous GitHub contents are retained locally before replacement. The earlier implementation's Python sources and environment recipe are preserved in `training/archive/previous_public_release/`; the public listening showcase is in `demo/`, with explicit selection criteria and a reproducible builder.
