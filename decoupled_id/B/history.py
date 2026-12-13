"""Use every observed identity and every visible query in one video."""


def group_key(event):
    return event["video_id"]


def observations(frame, event):
    return frame
