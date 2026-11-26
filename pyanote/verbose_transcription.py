"""Map pyannote turns or Nemotron clips to the API transcription schema."""

from bisect import bisect_right
from collections import defaultdict

from app.schemas.audio import AudioTranscriptionVerbose, Segment, Word


def build_verbose_transcription(turns, word_entries, *, language, duration):
    segments = [
        Segment(
            start=turn["start"],
            end=turn["end"],
            text=turn["text"],
            speaker=turn.get("speaker"),
            words=[],
        )
        for turn in turns
    ]
    words = [
        Word(
            word=entry["text"],
            start=entry.get("start"),
            end=entry.get("end"),
            score=entry.get("score"),
            speaker=entry.get("speaker"),
        )
        for entry in word_entries
    ]

    turns_by_speaker = defaultdict(list)
    for segment in sorted(segments, key=lambda segment: segment.start):
        turns_by_speaker[segment.speaker].append(segment)
    for word in words:
        if word.start is None or word.end is None:
            continue
        speaker_turns = turns_by_speaker.get(word.speaker, ())
        midpoint = (word.start + word.end) / 2
        index = bisect_right(speaker_turns, midpoint, key=lambda turn: turn.start) - 1
        if index >= 0 and midpoint <= speaker_turns[index].end:
            speaker_turns[index].words.append(word)

    return AudioTranscriptionVerbose(
        segments=segments,
        word_segments=[word.model_dump() for word in words],
        language=language,
        duration=duration,
        text=" ".join(
            segment.text.strip() for segment in segments if segment.text.strip()
        ),
        words=words,
    )
