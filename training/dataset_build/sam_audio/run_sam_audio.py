import argparse
from pathlib import Path

import torch
import torchaudio

from sam_audio import SAMAudio, SAMAudioProcessor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SAM-Audio text-prompted separation on all WAV files in a folder."
    )

    parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Folder containing input WAV files.",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help='Text prompt, e.g. "footsteps".',
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to locally downloaded SAM-Audio model.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where target and residual WAV files are saved.",
    )

    parser.add_argument(
        "--predict_spans",
        action="store_true",
        help="Enable automatic temporal span prediction.",
    )

    parser.add_argument(
        "--reranking_candidates",
        type=int,
        default=1,
        help="Number of separation candidates.",
    )

    return parser.parse_args()


def save_audio(audio, output_path, sample_rate):
    """
    Save one SAM-Audio output robustly.
    """

    if isinstance(audio, (list, tuple)):
        audio = audio[0]

    audio = audio.detach().cpu()

    # torchaudio.save expects [channels, samples]
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)

    # In case a batch dimension remains
    if audio.ndim == 3 and audio.shape[0] == 1:
        audio = audio.squeeze(0)

    torchaudio.save(
        str(output_path),
        audio,
        sample_rate,
    )


def main():
    args = parse_args()

    # ------------------------------------------------------------
    # Device selection
    # ------------------------------------------------------------

    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    input_folder = Path(args.input_folder)
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)

    if not input_folder.exists():
        raise FileNotFoundError(
            f"Input folder not found: {input_folder}"
        )

    if not input_folder.is_dir():
        raise NotADirectoryError(
            f"Input path is not a folder: {input_folder}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Find WAV files
    # ------------------------------------------------------------

    audio_files = sorted(input_folder.glob("*.wav"))

    if len(audio_files) == 0:
        raise RuntimeError(
            f"No WAV files found in: {input_folder}"
        )

    print("=" * 70)
    print("SAM-Audio folder inference")
    print("=" * 70)

    print(f"Device:     {device} ({device_name})")
    print(f"Input:      {input_folder}")
    print(f"Output:     {output_dir}")
    print(f"Prompt:     {args.prompt}")
    print(f"Model:      {model_path}")
    print(f"Spans:      {args.predict_spans}")
    print(f"Candidates: {args.reranking_candidates}")
    print(f"WAV files:  {len(audio_files)}")

    print("=" * 70)

    # ------------------------------------------------------------
    # Load model once
    # ------------------------------------------------------------

    print("\nLoading processor...")

    processor = SAMAudioProcessor.from_pretrained(
        str(model_path)
    )

    print("Loading model...")

    model = SAMAudio.from_pretrained(
        str(model_path)
    )

    model = model.eval().to(device)

    sample_rate = processor.audio_sampling_rate

    print(f"Model ready. Output sample rate: {sample_rate} Hz")

    # ------------------------------------------------------------
    # Process files
    # ------------------------------------------------------------

    for index, audio_path in enumerate(audio_files, start=1):

        print()
        print("-" * 70)
        print(
            f"[{index}/{len(audio_files)}] "
            f"Processing: {audio_path.name}"
        )
        print("-" * 70)

        try:

            # ----------------------------------------------------
            # Preprocess
            # ----------------------------------------------------

            batch = processor(
                audios=[str(audio_path)],
                descriptions=[args.prompt],
            ).to(device)

            # ----------------------------------------------------
            # Separation
            # ----------------------------------------------------

            with torch.inference_mode():

                result = model.separate(
                    batch,
                    predict_spans=args.predict_spans,
                    reranking_candidates=args.reranking_candidates,
                )

            # ----------------------------------------------------
            # Output paths
            # ----------------------------------------------------

            stem = audio_path.stem

            target_path = (
                output_dir /
                f"{stem}_target.wav"
            )

            residual_path = (
                output_dir /
                f"{stem}_residual.wav"
            )

            # ----------------------------------------------------
            # Save
            # ----------------------------------------------------

            save_audio(
                result.target,
                target_path,
                sample_rate,
            )

            save_audio(
                result.residual,
                residual_path,
                sample_rate,
            )

            print(f"Target:   {target_path}")
            print(f"Residual: {residual_path}")

            # Clean file-specific tensors before next sound
            del batch
            del result

        except Exception as e:

            print(
                f"ERROR processing {audio_path.name}: {e}"
            )

            # Continue with the remaining files
            continue

    print()
    print("=" * 70)
    print("SAM-Audio folder inference complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()