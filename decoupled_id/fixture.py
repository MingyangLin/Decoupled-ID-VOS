"""Small generated OVIS-format videos for exercising the complete pipeline."""

import json
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image


def _rle(mask):
    runs = [sum(1 for _ in run) for _, run in groupby(mask.flatten(order="F"))]
    if mask[0, 0]:
        runs.insert(0, 0)
    return {"size": list(mask.shape), "counts": runs}


def make_fixture(root: Path, videos=8, length=21) -> Path:
    root.mkdir(parents=True, exist_ok=False)
    height, width = 56, 84
    data = {
        "info": {"description": "Generated rectangles for software validation only"},
        "videos": [], "annotations": [], "categories": [{"id": 1, "name": "tile"}],
    }
    colors = [(202, 58, 50), (56, 167, 92), (206, 68, 50)]
    for video_id in range(1, videos + 1):
        folder = f"clip_{video_id:02}"
        directory = root / "frames" / folder
        directory.mkdir(parents=True)
        filenames = []
        tracks = [
            {"id": video_id * 10 + index, "category_id": 1, "video_id": video_id,
             "iscrowd": 0, "segmentations": [], "bboxes": [], "areas": []}
            for index in range(3)
        ]
        for frame in range(length):
            canvas = np.full((height, width, 3), (34, 48, 65), np.uint8)
            positions = [(5 + (frame + video_id) % 16, 7) if frame < 12 else None,
                         (43 - frame % 8, 33),
                         (11 + frame % 4, 9) if frame >= 11 else None]
            masks = []
            for position in positions:
                mask = np.zeros((height, width), bool)
                if position is not None:
                    x, y = position
                    mask[y:y+12, x:x+13] = True
                masks.append(mask)
            # Later objects occlude earlier ones, so instance masks stay disjoint.
            for index, (track, mask) in enumerate(zip(tracks, masks)):
                for front in masks[index + 1:]:
                    mask &= ~front
                if mask.any():
                    canvas[mask] = colors[index]
                    yy, xx = np.where(mask)
                    bbox = [int(xx.min()), int(yy.min()),
                            int(xx.max()-xx.min()+1), int(yy.max()-yy.min()+1)]
                    track["segmentations"].append(_rle(mask))
                    track["bboxes"].append(bbox)
                    track["areas"].append(int(mask.sum()))
                else:
                    for key in ("segmentations", "bboxes", "areas"):
                        track[key].append(None)
            filename = f"{folder}/{frame:04}.png"
            Image.fromarray(canvas).save(root / "frames" / filename)
            filenames.append(filename)
        data["videos"].append({"id": video_id, "height": height, "width": width,
                               "length": length, "file_names": filenames})
        data["annotations"].extend(tracks)
    path = root / "annotations_train.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
