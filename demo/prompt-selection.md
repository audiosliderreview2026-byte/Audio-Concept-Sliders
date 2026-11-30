# Prompt-dataset listening comparison

These pages expose the complete compared prompt datasets, not a subset chosen to demonstrate a statistical conclusion.

- **Editing:** 4,720 files, 236 neutral source recordings × 20 adjective conditions. Each source has the same original across adjectives. The source collection had already been filtered before this website or the earlier metrics analysis.
- **Generation:** 3,200 files, 160 seeds × 20 adjective-plus-footsteps prompts, plus 160 neutral “footsteps” controls. Matching seeds across prompts are not recordings of the same original event.
- The complete library also retains all 300 neutral training originals, including those without a complete edited set.

Maniacal and Tranquil are the first two prompt cards on both pages, as requested. Other adjectives follow alphabetically. Every source/seed exposes all 20 adjectives. No individual output is removed because it sounds unconvincing or has a low score.

For initial browsing, sources and seeds in **both** pipelines are ranked by their mean CLAP audio/text similarity to the generic query `footsteps`, equally averaged over the 20 adjective outputs. Scores come from the existing public `evaluation/prompt_comparison/clip_scores.csv` snapshot. This makes promising footstep examples easier to find without selecting a different criterion for each pipeline. It is **not** a validated measure of plausibility, rhythm diversity or emotion. Alternative source-ID/seed-number ordering, previous/next and random navigation remain available.

The interface invites comparisons of recognizable impacts, rhythm, walk and sound texture. These listening examples do not establish a quantitative or causal superiority claim: populations and their selection differ. The earlier inconclusive or contrary automatic-metric results remain in the repository; this site does not alter them.

For consistent web playback under the hosting size limit, both complete prompt corpora and neutral training references are encoded with exactly the same command settings: ffmpeg libopus, 56 kb/s, constrained VBR, audio application, WebM container, metadata removed. No gain change, peak/RMS normalization or loudness filtering is requested. Codec delay and lossy approximation mean these previews are not sample-identical to source WAVs. Lossless WAV release archives remain the reference for critical audio inspection and acoustic measurements. The five-second study demo audio remains lossless FLAC.

`build_prompt_demos.py` reproduces the manifests and ordering. `prompt-samples.json` has only media identities, adjective labels, source/seed groups and descriptive ordering scores; no participant identifiers or free-text responses are used.
