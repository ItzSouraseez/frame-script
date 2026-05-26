"""
cli.py — Command-line interface for FrameScript.

Usage:
    python -m framescript.cli --input video.mp4 --output ./output

Run `python -m framescript.cli --help` for full option reference.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="framescript",
        description=(
            "FrameScript — Local, offline video transcription with accurate timestamps.\n"
            "Uses faster-whisper (CTranslate2 backend) and ffmpeg.\n\n"
            "Example:\n"
            "  python -m framescript.cli \\\n"
            "    --input video.mp4 \\\n"
            "    --output ./transcript_output \\\n"
            "    --model large-v3 \\\n"
            "    --device auto \\\n"
            "    --word-timestamps"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ---- Required / core ----
    parser.add_argument(
        "--input", "-i",
        required=True,
        type=Path,
        metavar="VIDEO_FILE",
        help="Path to the input video file (mp4, mov, mkv, webm, etc.).",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        type=Path,
        metavar="OUTPUT_DIR",
        help="Directory where transcript files will be written.",
    )

    # ---- Model / device ----
    parser.add_argument(
        "--model", "-m",
        default="large-v3",
        dest="model_size",
        metavar="MODEL",
        help=(
            "Whisper model size. Options: tiny, base, small, medium, large-v1, "
            "large-v2, large-v3, distil-large-v2. Default: large-v3."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device. 'auto' prefers CUDA if available. Default: auto.",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        dest="compute_type",
        choices=["float32", "float16", "int8_float16", "int8"],
        help=(
            "Numeric precision for inference. "
            "Defaults: int8 on CPU, float16 on CUDA. "
            "Use int8_float16 for mixed-precision CUDA."
        ),
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        dest="cpu_threads",
        metavar="N",
        help="Number of CPU threads for inference (0 = all available). Default: 0.",
    )

    # ---- Accuracy / search ----
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        dest="beam_size",
        metavar="N",
        help="Beam search width. Higher = more accurate, slower. Default: 5.",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=5,
        dest="best_of",
        metavar="N",
        help="Number of candidates when sampling (temperature > 0). Default: 5.",
    )
    parser.add_argument(
        "--language",
        default=None,
        metavar="LANG",
        help="Language code, e.g. 'en', 'fr'. None = auto-detect. Default: None.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        metavar="T",
        help="Sampling temperature. 0 = deterministic beam search. Default: 0.",
    )
    parser.add_argument(
        "--condition-on-previous-text",
        dest="condition_on_previous_text",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Condition on previous text for better consistency. "
            "WARNING: Disabling this is recommended if you see repetition loops "
            "(e.g. 'yeah yeah...'). Default: disabled."
        ),
    )

    # ---- VAD ----
    vad_group = parser.add_argument_group("VAD (Voice Activity Detection)")
    vad_group.add_argument(
        "--vad-filter",
        dest="vad_filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable VAD filtering (removes silence). Default: enabled.",
    )
    vad_group.add_argument(
        "--vad-min-silence-ms",
        type=int,
        default=500,
        dest="vad_min_silence_ms",
        metavar="MS",
        help="Minimum silence duration (ms) to split a segment. Default: 500.",
    )
    vad_group.add_argument(
        "--vad-threshold",
        type=float,
        default=0.5,
        dest="vad_threshold",
        metavar="T",
        help="VAD voice probability threshold (0–1). Lower = more sensitive. Default: 0.5.",
    )
    vad_group.add_argument(
        "--vad-speech-pad-ms",
        type=int,
        default=400,
        dest="vad_speech_pad_ms",
        metavar="MS",
        help="Padding added around detected speech regions (ms). Default: 400.",
    )

    # ---- Timestamps ----
    ts_group = parser.add_argument_group("Timestamps")
    ts_group.add_argument(
        "--word-timestamps",
        dest="word_timestamps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable word-level timestamps. Default: enabled.",
    )

    # ---- Audio ----
    audio_group = parser.add_argument_group("Audio Extraction")
    audio_group.add_argument(
        "--no-normalize",
        dest="no_normalize",
        action="store_true",
        default=False,
        help="Skip EBU R128 loudness normalisation. Default: normalisation enabled.",
    )
    audio_group.add_argument(
        "--audio-codec",
        default="pcm_s16le",
        dest="audio_codec",
        choices=["pcm_s16le", "flac"],
        help="Intermediate audio codec. WAV (pcm_s16le) or FLAC. Default: pcm_s16le.",
    )

    # ---- Output control ----
    out_group = parser.add_argument_group("Output Options")
    out_group.add_argument(
        "--no-word-timestamps-in-json",
        dest="no_words_in_json",
        action="store_true",
        default=False,
        help="Omit word-level data from JSON output (smaller file). Default: include.",
    )
    out_group.add_argument(
        "--keep-audio",
        dest="keep_audio",
        action="store_true",
        default=False,
        help="Keep the extracted audio file after transcription. Default: delete.",
    )

    # ---- Misc ----
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Enable verbose debug logging.",
    )

    return parser


# ---------------------------------------------------------------------------
# Config construction from parsed args
# ---------------------------------------------------------------------------

def _build_pipeline_config(args: argparse.Namespace):
    """Construct a PipelineConfig from parsed CLI arguments."""
    from .config import (
        AudioConfig,
        PipelineConfig,
        TranscriptionConfig,
        VADConfig,
    )

    # Resolve default compute type per device.
    compute_type = args.compute_type
    if compute_type is None:
        if args.device == "cuda":
            compute_type = "float16"
        elif args.device == "cpu":
            compute_type = "int8"
        else:
            # "auto" — pick sensible default; load_model will finalise.
            compute_type = "int8"

    vad_cfg = VADConfig(
        min_silence_duration_ms=args.vad_min_silence_ms,
        threshold=args.vad_threshold,
        speech_pad_ms=args.vad_speech_pad_ms,
    )

    transcription_cfg = TranscriptionConfig(
        model_size=args.model_size,
        device=args.device,
        compute_type=compute_type,
        beam_size=args.beam_size,
        best_of=args.best_of,
        language=args.language,
        temperature=args.temperature,
        condition_on_previous_text=args.condition_on_previous_text,
        word_timestamps=args.word_timestamps,
        vad_filter=args.vad_filter,
        vad=vad_cfg,
        cpu_threads=args.cpu_threads,
    )

    audio_cfg = AudioConfig(
        normalize=not args.no_normalize,
        codec=args.audio_codec,
    )

    return PipelineConfig(
        transcription=transcription_cfg,
        audio=audio_cfg,
        verbose=args.verbose,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    """
    CLI entry point.

    Returns exit code: 0 = success, 1 = error.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # --- Import pipeline components (deferred to avoid slow imports on --help)
    from .audio_extraction import extract_audio, validate_input_file, get_duration
    from .transcription import load_model, transcribe
    from .exporters import export_all
    from .config import PipelineConfig

    try:
        pipeline_cfg = _build_pipeline_config(args)
        video_path: Path = args.input.resolve()
        output_dir: Path = args.output.resolve()

        # ----- Validate input ------------------------------------------------
        logger.info("FrameScript — Video Transcription Pipeline")
        logger.info("Input  : %s", video_path)
        logger.info("Output : %s", output_dir)

        validate_input_file(video_path, pipeline_cfg)
        duration = get_duration(video_path)
        logger.info("Duration: %.1f seconds (%.1f minutes)", duration, duration / 60)

        # ----- Audio extraction ----------------------------------------------
        audio_temp_dir = output_dir / ".framescript_tmp"
        audio_path = extract_audio(
            video_path=video_path,
            output_dir=audio_temp_dir,
            cfg=pipeline_cfg.audio,
            temp_dir=audio_temp_dir,
        )

        # ----- Transcription -------------------------------------------------
        model = load_model(pipeline_cfg.transcription)

        def _progress(current: float, total: float) -> None:
            pct = min(100.0, current / max(total, 0.001) * 100)
            print(f"\r  Progress: {pct:5.1f}%", end="", flush=True)

        transcript = transcribe(
            audio_path=audio_path,
            source_video_path=video_path,
            duration=duration,
            cfg=pipeline_cfg.transcription,
            model=model,
            progress_callback=_progress,
        )
        print()  # newline after progress

        # ----- Export --------------------------------------------------------
        include_words_in_json = not args.no_words_in_json
        output_paths = export_all(
            transcript=transcript,
            output_dir=output_dir,
            include_words=include_words_in_json,
        )

        # ----- Cleanup -------------------------------------------------------
        if not args.keep_audio:
            try:
                audio_path.unlink()
                audio_temp_dir.rmdir()
            except OSError:
                pass

        # ----- Summary -------------------------------------------------------
        logger.info("")
        logger.info("=" * 60)
        logger.info("  Transcription complete!")
        logger.info("  Language   : %s (%.0f%% confidence)",
                    transcript.language.upper(),
                    transcript.language_probability * 100)
        logger.info("  Segments   : %d", len(transcript.segments))
        logger.info("  Words      : %d", len(transcript.words))
        logger.info("  Outputs:")
        for fmt, path in output_paths.items():
            logger.info("    %-6s → %s", fmt.upper(), path)
        logger.info("=" * 60)

        return 0

    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc)
        return 1
    except ValueError as exc:
        logger.error("Invalid input: %s", exc)
        return 1
    except RuntimeError as exc:
        logger.error("Runtime error: %s", exc)
        return 1
    except ImportError as exc:
        logger.error("Missing dependency: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
