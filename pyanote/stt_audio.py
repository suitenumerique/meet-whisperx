"""Audio clipping shared by the transcription backends."""

from math import isfinite


def clip_samples(num_samples, cut_points, sample_rate, max_duration):
    """Turn pyannote's safe cuts into contiguous, bounded sample ranges."""
    boundaries = [0]
    for point in () if cut_points is None else cut_points:
        point = float(point)
        if not isfinite(point):
            raise ValueError("Cut points must be finite timestamps in seconds")
        sample = round(point * sample_rate)
        if sample < boundaries[-1] or sample > num_samples:
            raise ValueError("Cut points must be ordered and within the waveform")
        boundaries.append(sample)
    boundaries.append(num_samples)

    max_samples = round(max_duration * sample_rate)
    return [
        (chunk_start, min(chunk_start + max_samples, end))
        for start, end in zip(boundaries, boundaries[1:])
        for chunk_start in range(start, end, max_samples)
    ]
