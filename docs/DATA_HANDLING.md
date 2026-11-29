# Shared response-data handling

The shared analysis database is newly constructed from a read-only research snapshot. It is not a copy of the live app database and must never be deployed as one.

- Real Prolific identifiers are replaced with stable random-keyed aliases (`participant_…`), consistent across phases. Neither the private key nor a mapping is published.
- Whole feedback records/events are removed, including volume-change explanations and general feedback. Free-text integrity details and invalidation reasons are not exported.
- Prolific study/session IDs, browser screen UUIDs, authentication/session/playback tokens, permissions, request hashes, URLs and rendered HTML are removed. Screen/event identifiers needed for checkpoint grouping are keyed hashes.
- Absolute dates are shifted independently per participant to a synthetic epoch. Within-participant elapsed times, trial response times and break durations are preserved. Calendar dates and cross-participant temporal overlap cannot be reconstructed from the shared dates.
- Raw study-control, playback-permission, preview-token and assignment-override tables are excluded. Actual sound references and trial metadata remain in response payloads; live randomized-session state is not shared.
- Notebook outputs/widget state are cleared, hardcoded participant references are pseudonymized, and private source databases/backups/keys are excluded from Git and releases.

These are de-identification/pseudonymization measures, not a promise of anonymity against every auxiliary dataset. `user_id` describes an experiment-specific trial-order slot, not a person's identity.

## Tables

| Table | Analysis use |
|---|---|
| `participants` | Anonymous participant alias, synthetic session dates, legacy user slot and `is_internal_test` |
| `phase_assignments` | Per-phase slot, validity and sharing status |
| `trial_data` | Main/practice/calibration/attention/repeated trial answers and JSON stimulus/timing metadata |
| `research_events` | De-identified screen/playback/checkpoint timing records |
| `integrity_flags` | Structured diagnostic codes/severity; no free-text detail |

Payloads retain original field names for compatibility, including `Emotion_A/B`, `plausibilite` (naturalness), `integrite` (artefacts), `ground_type`, `walker_identity` and `environment`. Conditional missing answers stay missing. `section='consistency'` marks the final duplicated trial and must not be counted as another independent main trial. Stimulus records retain source, method, alpha, segment, display order and playback-version fields where originally recorded.

Export new snapshots with `scripts/anonymize_results.py SOURCE DEST --key-file /PRIVATE/location/key`. Add `--internal-id YOUR_TEST_ACCOUNT` for each account that should be marked as an internal test. Keep the key outside the checkout and retain it privately only if future releases should use the same aliases. Do not publish raw exports from `app/export_results.py` without this separate privacy step. Sharing an updated snapshot also requires clearing notebook outputs and rerunning the validation checks.
