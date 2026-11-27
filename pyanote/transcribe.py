"""Transcribe one file with Whisper or Nemotron and pyannoteAI Local."""

import argparse
from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

logger = logging.getLogger("pyanote")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("audio", nargs="?", type=Path, help="Input audio/video file")
    inputs.add_argument("--audio-file", type=Path, help="File to transcribe")
    parser.add_argument(
        "--warmup-file",
        type=Path,
        help="Short audio file to process once before the input",
    )
    parser.add_argument("-o", "--output", type=Path, help="Output JSON path")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show pyannote progress, CPU activity between ASR calls, and ASR timings",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Diarization batch size"
    )
    parser.add_argument(
        "--stt-backend",
        choices=("whisper", "nemotron"),
        default="whisper",
        help="ASR backend (default: whisper)",
    )
    parser.add_argument(
        "--stt-batch-size", type=int, default=8, help="ASR batch size (default: 8)"
    )
    parser.add_argument(
        "--stt-only",
        action="store_true",
        help="Benchmark Nemotron and save clip transcripts without speaker labels",
    )
    parser.add_argument(
        "--no-word-timestamps",
        action="store_true",
        help="Skip Nemotron CTC alignment while keeping pyannote's audio preparation",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        metavar="FILE",
        help="UTF-8 vocabulary hints for Nemotron, one term or phrase per line",
    )
    parser.add_argument(
        "--context", metavar="TEXT", help="Brief recording background for Nemotron"
    )
    parser.add_argument(
        "--language", help="Language code for Nemotron JSON metadata (default: und)"
    )
    parser.add_argument(
        "--nemotron-url",
        default="http://127.0.0.1:8000/v1",
        help="vLLM API base URL for Nemotron (default: %(default)s)",
    )
    parser.add_argument(
        "--mode", choices=("accuracy", "balance", "speed"), default="accuracy"
    )
    args = parser.parse_args()
    args.audio = args.audio_file or args.audio
    if not args.audio.is_file():
        parser.error(f"Input file does not exist: {args.audio}")
    if args.warmup_file is not None and not args.warmup_file.is_file():
        parser.error(f"Warm-up file does not exist: {args.warmup_file}")
    if not args.stt_only and args.batch_size < 8:
        parser.error("--batch-size must be at least 8")
    if args.stt_batch_size < 1:
        parser.error("--stt-batch-size must be at least 1")
    if args.stt_only and args.stt_backend != "nemotron":
        parser.error("--stt-only requires --stt-backend nemotron")
    if args.no_word_timestamps and args.stt_backend != "nemotron":
        parser.error("--no-word-timestamps requires --stt-backend nemotron")
    if args.language is not None:
        if args.stt_backend != "nemotron":
            parser.error("--language requires --stt-backend nemotron")
        args.language = args.language.strip()
        if not args.language:
            parser.error("--language must contain a language code")
    if args.context is not None:
        if args.stt_backend != "nemotron":
            parser.error("--context requires --stt-backend nemotron")
        args.context = args.context.strip()
        if not args.context:
            parser.error("--context must contain text")
    context_terms = ()
    if args.dictionary is not None:
        if args.stt_backend != "nemotron":
            parser.error("--dictionary requires --stt-backend nemotron")
        try:
            lines = args.dictionary.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError) as error:
            parser.error(f"Could not read dictionary {args.dictionary}: {error}")
        context_terms = tuple(term for line in lines if (term := line.strip()))
        if not context_terms:
            parser.error("--dictionary must contain at least one term")
    key = os.environ.get("PYA_JOBS_KEY")
    if not args.stt_only and not key:
        parser.error("Set PYA_JOBS_KEY to your pyannoteAI Run jobs API key")
    suffix = ".transcription.json"
    if args.stt_backend == "nemotron":
        if args.stt_only:
            suffix = ".nemotron-asr.json"
        elif args.no_word_timestamps:
            suffix = ".nemotron.no-word-timestamps.json"
        else:
            suffix = ".nemotron.transcription.json"
    output = args.output or args.audio.with_suffix(suffix)
    if output.resolve() == args.audio.resolve():
        parser.error("Output must differ from the input file")
    if args.warmup_file is not None and output.resolve() == args.warmup_file.resolve():
        parser.error("Output must differ from the warm-up file")
    if args.dictionary is not None and output.resolve() == args.dictionary.resolve():
        parser.error("Output must differ from the dictionary file")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    logger.setLevel(logging.DEBUG if args.verbose else logging.NOTSET)
    with ExitStack() as resources:
        run_job(args, key, output, context_terms, resources)


def run_job(args, key, output, context_terms, resources):
    started = perf_counter()
    logger.info("Starting job: %s", args.audio)
    if args.stt_backend == "nemotron":
        # Make the shared API schema importable when running this file directly.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from app.schemas.audio import AudioTranscriptionVerbose
        from faster_whisper.audio import decode_audio
        from nemotron_stt import BatchedNemotronSTT
        from verbose_transcription import build_verbose_transcription

        stt = BatchedNemotronSTT(
            batch_size=args.stt_batch_size,
            base_url=args.nemotron_url,
            context_terms=context_terms,
            context=args.context,
            word_timestamps=not args.no_word_timestamps,
        )
        resources.callback(stt.close)
        if args.stt_only:
            if args.warmup_file is not None:
                logger.info("Starting warm-up: %s", args.warmup_file)
                stt.transcribe(decode_audio(str(args.warmup_file), stt.sample_rate))
            logger.info("Transcribing benchmark input: %s", args.audio)
            segments = stt.transcribe(decode_audio(str(args.audio), stt.sample_rate))
            print(
                " ".join(segment["text"] for segment in segments if segment["text"]),
                flush=True,
            )
            result = build_verbose_transcription(
                segments,
                [],
                language=args.language or "und",
                duration=stt.audio_duration,
            )
            save_result(output, result.model_dump(mode="json"))
            return
    else:
        from whisper_stt import BatchedWhisperSTT

        stt = BatchedWhisperSTT(batch_size=args.stt_batch_size)

    logger.info("Importing inference libraries")
    from pyannoteai.local import Pipeline

    logger.info("Inference libraries imported")
    stage_started = perf_counter()
    logger.info(
        "Loading pyannote pipeline (batch_size=%d, mode=%s)",
        args.batch_size,
        args.mode,
    )
    pipeline = Pipeline(key, batch_size=args.batch_size, mode=args.mode)
    logger.info("Pyannote pipeline loaded in %.2fs", perf_counter() - stage_started)
    try:
        if args.warmup_file is not None:
            stage_started = perf_counter()
            logger.info("Starting warm-up: %s", args.warmup_file)
            transcribe_file(pipeline, args.warmup_file, stt, args.verbose, "warm-up")
            logger.info("Warm-up finished in %.2fs", perf_counter() - stage_started)
        if args.stt_backend == "nemotron":
            stt.audio_duration = None
        if args.no_word_timestamps:
            stt.unaligned_transcripts.clear()
        stage_started = perf_counter()
        logger.info(
            "Starting full pipeline for %s: diarization, ASR, and speaker assignment",
            args.audio,
        )
        result = transcribe_file(pipeline, args.audio, stt, args.verbose, "input")
        logger.info("Full pipeline finished in %.2fs", perf_counter() - stage_started)
        if args.no_word_timestamps:
            text = "\n".join(stt.unaligned_transcripts)
            print(text, flush=True)
            waveform = decode_audio(str(args.audio), stt.sample_rate)
            result = AudioTranscriptionVerbose(
                language=args.language or result.get("language") or "und",
                duration=len(waveform) / stt.sample_rate,
                text=text,
                segments=[],
                words=[],
                word_segments=[],
            ).model_dump(mode="json")
        else:
            turns = result["turn_level_transcription"]
            for turn in turns:
                print(
                    f"{turn['start']:8.2f}–{turn['end']:8.2f} "
                    f"{turn['speaker']}: {turn['text']}",
                    flush=True,
                )
            if args.stt_backend == "nemotron":
                duration = stt.audio_duration
                if duration is None:
                    waveform = decode_audio(str(args.audio), stt.sample_rate)
                    duration = len(waveform) / stt.sample_rate
                result = build_verbose_transcription(
                    turns,
                    result["word_level_transcription"],
                    language=args.language or result.get("language") or "und",
                    duration=duration,
                ).model_dump(mode="json")
        save_result(output, result)
    finally:
        logger.info("Releasing pyannote pipeline")
        pipeline.drop()
        logger.info("Pyannote pipeline released")
    logger.info("Job finished in %.2fs", perf_counter() - started)


def transcribe_file(pipeline, path, stt, verbose, stage):
    if not verbose:
        return pipeline.transcribe(str(path), stt)

    from pyannote_diagnostics import monitor_pyannote

    with monitor_pyannote(stt, stage):
        return pipeline.transcribe(str(path), stt, verbose=True)


def json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_result(output, result):
    logger.info("Saving transcription to %s", output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, default=json_default, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Transcription saved")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Transcription job failed")
        raise SystemExit(1)
