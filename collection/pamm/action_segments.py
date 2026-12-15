"""Frame labels use segment order, independent of planner/recovery action ids."""
import numpy as np


def frame_segment_ids(segments, frame_count):
    labels = np.full(frame_count, -1, np.int16)
    for index, segment in enumerate(segments):
        if index > np.iinfo(np.int16).max:
            raise ValueError("Too many action segments")
        start, stop = int(segment["t0"]), int(segment.get("t1", frame_count))
        if not 0 <= start <= stop <= frame_count:
            raise ValueError("Segment frame bounds are invalid")
        if segment.get("segment_id", index) != index:
            raise ValueError("Segment ids must match metadata order")
        labels[start:stop] = index
    return labels
