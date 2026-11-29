# Pretrained slider checkpoints

Sixteen historical LoRA adapters are available in the research snapshot release. [catalog.json](catalog.json) lists their exact filenames, byte sizes and SHA-256 digests. Download them from the repository root:

```bash
python scripts/fetch_assets.py --group checkpoints
```

Files are restored under `models/`, including `models/previous_release/`. They are adapters, not standalone AudioLDM2 backbones. Obtain the compatible backbone separately and respect its license. The study audio can be played without downloading any model.

## Use an adapter

Activate the training environment and configure imports:

```bash
conda activate audio-concept-sliders
export PYTHONPATH="$PWD/training${PYTHONPATH:+:$PYTHONPATH}"
python -m audioldm2_slider.generate_slider_evaluation_updated --help
```

The renderer accepts `--model_path`, `--lora_checkpoint`, `--lora_rank` and `--steps`, alongside input/output paths and generation settings. For the earlier adapter explicitly named `lora_emotion_200steps_rank8.pt`, an entry-point example is:

```bash
python -m audioldm2_slider.generate_slider_evaluation_updated \
  --model_path /path/to/the/compatible/audioldm2-backbone \
  --lora_checkpoint models/previous_release/lora_emotion_200steps_rank8.pt \
  --lora_rank 8 --steps 200 \
  --input_dir /path/to/input-wavs \
  --output_dir outputs/checkpoint-example
```

The rank and step count here are taken from that filename. The exact backbone revision, remaining training/generation configuration and relationship to any study stimulus are not established by its filename. Verify them before attempting exact reproduction. Do not assume every archived adapter generated the current study audio. Unknown catalog fields remain null rather than being guessed. A `.pt` adapter does not necessarily contain optimizer state or support exact training resumption.

## Document or release another checkpoint

Copy [MODEL_CARD_TEMPLATE.md](MODEL_CARD_TEMPLATE.md) and [metadata.template.json](metadata.template.json), replace placeholders and fill unknown fields only when verified. Store weights under ignored `models/` or `outputs/`, and distribute large binaries through a release. Add the file checksum and model card to the catalog and update the asset manifest/downloader when publishing a new bundle. Never put credentials, private dataset paths or participant information in a model card.
