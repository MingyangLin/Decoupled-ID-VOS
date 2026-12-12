"""Pool historical IDs across categories, keeping the original query masks.

The cache contains every visible instance. Track IDs are unique within one
video, so each object still has its own memory even when categories mix.
"""


def group_key(event):
    return event["video_id"]


def observations(frame, event):
    """Include every observed track regardless of the query category."""
    return frame
