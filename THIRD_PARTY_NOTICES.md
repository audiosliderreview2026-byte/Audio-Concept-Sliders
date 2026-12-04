# Third-party code, models and audio

The project builds on AudioLDM2, Diffusers, PyTorch, Transformers, CLAP and scientific Python libraries. Their code/model licenses remain applicable. The upstream AudioLDM2 license and reference dependency declarations are retained in `vendor/AudioLDM2/`; that folder is attribution/reference material, not an installed backbone implementation. The training package uses Diffusers and the `audioldm` audio frontend.

Download pretrained backbones and CLAP weights from their original publishers. A LoRA adapter does not include or replace the model's license.

Walker2/plugin, Turchet synthesis and YouTube-derived audio have distinct provenance. No blanket open-source license is asserted over the audio or participant records by this repository. Verify the original source permissions for redistribution or any subsequent use. Third-party library licenses are not changed by this consolidation.

## Thesis illustrations and paper

The imported `thesis_figures/` package preserves its source map, manifest and asset-specific notices. In particular, its Ableton screenshot and reproduced AudioLDM 2 architecture illustration remain third-party material, not newly licensed original code. Frozen illustrations, display-only heatmap reconstructions and Python-generated plots have different provenance; consult `thesis_figures/README.md` and `manifest.json`. Chapter 6 figures do not include or release unpublished underlying recordings.

The accompanying preprint is hosted by HAL under its stated CC BY-NC-SA 4.0 terms. Linking/citing it does not change the license status of the code, datasets, models or other material in this repository.
