"""Keep one independent identity history per OVIS video and category."""


def group_key(event):
    return event["video_id"], event["category_id"]


def observations(frame, event):
    """Only identities of the requested category can enter this history."""
    return (obs for obs in frame if obs["category_id"] == event["category_id"])
