# Prompt generation versus editing

These exploratory comparisons evaluate prompt-generated footsteps and edited neutral recordings for the same adjective sets. CLAP alignment, per-adjective embedding diversity, spectral distance and rhythm/event measurements address different properties; none should be interpreted as proof that one regime is universally better.

Download `training_audio` and `generated_prompt_audio`. `comparison_cache` optionally restores the saved CLAP/spectral/rhythm embeddings to avoid recomputing. Start with `encode_clap.py`, then the comparison, atlas, spectral and rhythm scripts. Set `CLAP_MODEL`/`CLAP_REVISION` if needed. Launch these scripts from `app/` so the relative paths in existing CSV inventories resolve, for example `cd app && python ../evaluation/prompt_comparison/encode_clap.py`.

The notebook contains an event-detection review. Saved figure PDFs and summary CSVs document the exploratory snapshot. These analyses compare adjectives within both regimes before aggregation; sample counts and dependence between sources must be retained when interpreting diversity.
