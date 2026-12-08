"""Frozen-gallery replay for the six offline association baselines."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from itertools import groupby

import numpy as np

from .data import mask_iou


GROUPS = ("iou", "last", "fifo", "diversity", "fixed", "decay")
# Gallery capacity is per identity. Ages and decay constants use annotated steps.
STRUCTURE_DEFAULTS = {
    "capacity": 6, "prototype_minimum": 0.55, "duplicate_threshold": 0.95,
    "ema_previous": 0.8, "weight_id": 1.0, "weight_geo": 0.5, "weight_env": 0.25,
    "decay_geo_steps": 3.0, "decay_env_steps": 12.0, "extrapolate_steps": 3,
    "box_scale": [1.0, 1.0, 0.5, 0.5],
    "sigma_initial": 0.08, "sigma_per_step": 0.01, "sigma_cap": 0.25,
}


def sigma(age):
    """Geometry bandwidth at an age measured in annotation steps."""
    cfg = STRUCTURE_DEFAULTS
    return min(cfg["sigma_cap"], cfg["sigma_initial"] + cfg["sigma_per_step"] * age)


def _unit(value):
    if value is None:
        return None
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not vector.size:
        raise ValueError("A cached descriptor must be a nonempty vector or None.")
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-8:
        return None
    return vector / length


def _mapped_cosine(prototypes, vector):
    if not prototypes or vector is None:
        return math.nan
    value = np.max(np.asarray(prototypes) @ vector)
    return (1 + float(np.clip(value, -1, 1))) / 2


def _update_prototypes(bank, vector):
    cfg = STRUCTURE_DEFAULTS
    if not bank:
        bank.append(vector)
        return
    stack = np.asarray(bank)
    similarities = np.clip((1 + stack @ vector) * 0.5, 0, 1)
    nearest = int(similarities.argmax())
    best = similarities[nearest]
    if best <= cfg["prototype_minimum"]:
        return
    if best > cfg["duplicate_threshold"]:
        gamma = cfg["ema_previous"]
        bank[nearest] = _unit(gamma * bank[nearest] + (1 - gamma) * vector)
        return
    if len(bank) == cfg["capacity"]:
        # Upper triangle in lexicographic order gives reproducible tie handling.
        left, right = np.triu_indices(len(bank), k=1)
        closest = int(np.argmax((stack @ stack.T)[left, right]))
        merged = _unit(bank[left[closest]] + bank[right[closest]])
        if merged is not None:
            bank[left[closest]] = merged
        del bank[right[closest]]
    bank.append(vector)


@dataclass
class _Track:
    count: int = 0
    last_mask: object = None
    recent: deque = field(default_factory=lambda: deque(maxlen=STRUCTURE_DEFAULTS["capacity"]))
    prototypes: list = field(default_factory=list)
    geometry: deque = field(default_factory=lambda: deque(maxlen=2))
    environment: object = None
    environment_step: int | None = None

    def observe(self, step, observation):
        self.count += 1
        self.last_mask = observation["mask"]
        box = _box(observation)
        if box is not None:
            self.geometry.append((step, box))
        appearance = _unit(observation["appearance"])
        if appearance is not None:
            self.recent.append(appearance)
            _update_prototypes(self.prototypes, appearance)
        environment = _unit(observation["environment"])
        if environment is not None:
            self.environment, self.environment_step = environment, step


def _box(observation):
    if observation["box"] is None:
        return None
    box = np.asarray(observation["box"], dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("Expected a normalized (cx, cy, width, height) box.")
    return box if np.isfinite(box).all() and np.all(box[2:] > 0) else None


def _geometry(track, box, query_step):
    if not track.geometry or box is None:
        return math.nan, math.nan
    step, last = track.geometry[-1]
    age = query_step - step
    prediction = last
    if len(track.geometry) == 2 and age <= STRUCTURE_DEFAULTS["extrapolate_steps"]:
        previous_step, previous = track.geometry[0]
        prediction = np.clip(last + (last - previous) * age / (step - previous_step), 0, 1)
    residual = (prediction - box) * STRUCTURE_DEFAULTS["box_scale"]
    score = math.exp(-float(residual @ residual) / (2 * sigma(age) ** 2))
    mask = track.last_mask
    height, width = mask["size"] if isinstance(mask, dict) else mask.shape
    pixels = np.array((width, height))
    diagonal = np.linalg.norm(last[2:] * pixels)
    displacement = np.linalg.norm((box[:2] - last[:2]) * pixels) / diagonal
    return score, float(displacement)


def _fuse(identity, geometry, environment, geo_weight, env_weight):
    # An unavailable appearance makes this edge incomparable, even when a
    # geometry/environment score exists. Those raw scores remain diagnostic.
    if not np.isfinite(identity):
        return math.nan
    denominator = STRUCTURE_DEFAULTS["weight_id"]
    numerator = denominator * identity
    if np.isfinite(geometry):
        numerator += geo_weight * geometry
        denominator += geo_weight
    if np.isfinite(environment):
        numerator += env_weight * environment
        denominator += env_weight
    return numerator / denominator


@dataclass
class Prepared:
    group: str
    old_ids: tuple
    truth: tuple
    scores: np.ndarray
    history_counts: dict
    prototype_counts: dict
    geometry_scores: np.ndarray
    geometry_ages: dict
    environment_ages: dict
    displacements: np.ndarray
    ious: np.ndarray
    candidate_valid: np.ndarray
    # Derived solely from observable scores. Compute once for a threshold sweep.
    best_column: np.ndarray = field(init=False)
    best_score: np.ndarray = field(init=False)
    mutual_margin: np.ndarray = field(init=False)
    may_open: np.ndarray = field(init=False)

    def __post_init__(self):
        rows, columns = self.scores.shape
        self.best_column = np.zeros(rows, dtype=int)
        self.best_score = np.full(rows, -np.inf)
        self.mutual_margin = np.full(rows, -np.inf)
        self.may_open = self.candidate_valid.copy()
        if not rows or not columns:
            return
        available = np.isfinite(self.scores)
        comparable = np.where(available, self.scores, -np.inf)
        self.may_open &= available.all(axis=1)
        self.best_column = comparable.argmax(axis=1)
        self.best_score = comparable[np.arange(rows), self.best_column]
        row_order = np.sort(comparable, axis=1)
        col_order = np.sort(comparable, axis=0)
        for row, column in enumerate(self.best_column):
            score = self.best_score[row]
            if not np.isfinite(score):
                continue
            row_gap = score - row_order[row, -2] if columns > 1 else math.inf
            at_column_top = score == col_order[-1, column]
            col_gap = score - col_order[-2, column] if rows > 1 else math.inf
            if at_column_top:
                self.mutual_margin[row] = min(row_gap, col_gap)
            if self.group == "iou" and (score == 0 or row_gap == 0 or (at_column_top and col_gap == 0)):
                self.may_open[row] = False


def decide(prepared, tau_rec, margin, tau_new):
    """Return an old ID, 'new', or 'defer' for each anonymous candidate.

    Positive bidirectional margins make qualified edges disjoint. Taking each
    qualified edge maximizes the sum of (score - tau_rec) with dummy utility 0;
    at exact equality we deterministically prefer the qualified real edge.
    """
    if not (0 <= tau_new < tau_rec <= 1 and 0 < margin <= 1):
        raise ValueError("Require 0 <= tau_new < tau_rec <= 1 and 0 < margin <= 1.")
    result = ["defer"] * len(prepared.best_score)
    for row in np.flatnonzero(prepared.may_open & (prepared.best_score < tau_new)):
        result[row] = "new"
    accepted = (prepared.best_score >= tau_rec) & (prepared.mutual_margin >= margin)
    for row in np.flatnonzero(accepted):
        result[row] = prepared.old_ids[prepared.best_column[row]]
    return result


def _query_rows(frame, event, seed):
    observations = [entry for entry in frame if entry["category_id"] == event["category_id"]]
    key = tuple(event[k] for k in ("video_id", "category_id", "t0", "tq"))
    random.Random(f"{seed}:{key}").shuffle(observations)
    truth = tuple(int(entry["track_id"]) for entry in observations)
    if len(set(truth)) != len(truth):
        raise ValueError("Duplicate track annotations in a query frame.")
    # Only the evaluator gets truth. The matcher sees aligned anonymous arrays.
    rows = [(entry["mask"], _box(entry), _unit(entry["appearance"]), _unit(entry["environment"]))
            for entry in observations]
    return truth, rows


def _score_event(tracks, frame, event, seed):
    cfg = STRUCTURE_DEFAULTS
    step = event["tq"]
    old_ids = tuple(sorted(tracks))
    truth, queries = _query_rows(frame, event, seed)
    shape = (len(queries), len(old_ids))
    matrices = {name: np.full(shape, np.nan) for name in GROUPS}
    geo_scores = np.full(shape, np.nan)
    moves = np.full(shape, np.nan)
    history_counts = {old: tracks[old].count for old in old_ids}
    counts = {name: {} for name in GROUPS}
    geo_age, env_age = {}, {}
    for col, old in enumerate(old_ids):
        track = tracks[old]
        if track.geometry:
            geo_age[old] = step - track.geometry[-1][0]
        if track.environment_step is not None:
            env_age[old] = step - track.environment_step
        decayed_geo = cfg["weight_geo"] * math.exp(-geo_age.get(old, 0) / cfg["decay_geo_steps"])
        decayed_env = cfg["weight_env"] * math.exp(-env_age.get(old, 0) / cfg["decay_env_steps"])
        counts["iou"][old] = 0  # The baseline stores a mask and no appearance prototypes.
        counts["last"][old] = int(bool(track.recent))
        counts["fifo"][old] = len(track.recent)
        for name in ("diversity", "fixed", "decay"):
            counts[name][old] = len(track.prototypes)
        for row, (mask, box, appearance, environment) in enumerate(queries):
            if mask is not None and track.last_mask is not None:
                matrices["iou"][row, col] = mask_iou(mask, track.last_mask)
            geo, moves[row, col] = _geometry(track, box, step)
            geo_scores[row, col] = geo
            if track.recent:
                matrices["last"][row, col] = _mapped_cosine([track.recent[-1]], appearance)
                matrices["fifo"][row, col] = _mapped_cosine(track.recent, appearance)
            identity = _mapped_cosine(track.prototypes, appearance)
            env = (_mapped_cosine([track.environment], environment)
                   if track.environment is not None else math.nan)
            matrices["diversity"][row, col] = identity
            matrices["fixed"][row, col] = _fuse(identity, geo, env, cfg["weight_geo"], cfg["weight_env"])
            matrices["decay"][row, col] = _fuse(identity, geo, env, decayed_geo, decayed_env)
    mask_valid = np.array([row[0] is not None for row in queries], dtype=bool)
    appearance_valid = np.array([row[2] is not None for row in queries], dtype=bool)
    return {
        name: Prepared(name, old_ids, truth, matrix, history_counts, counts[name], geo_scores,
                       geo_age, env_age, moves, matrices["iou"],
                       mask_valid if name == "iou" else appearance_valid)
        for name, matrix in matrices.items()
    }


def prepare_many(cache, events, seed):
    """Replay each shared video/category prefix once, never through a gap."""
    def order(e):
        return (e["video_id"], e["category_id"], e["t0"], e["tq"])
    ordered = sorted(events, key=order)
    for (video_id, category_id), family in groupby(ordered, key=lambda e: order(e)[:2]):
        frames = cache["videos"][video_id]
        tracks = {}
        next_step = 0
        for event in family:
            t0, tq = event["t0"], event["tq"]
            if not 0 <= t0 < tq:
                raise ValueError("Expected 0 <= last registered step < query step.")
            # A query never updates the bank for its own event. Later events may
            # legitimately include that same frame within their specified prefix.
            for step in range(next_step, t0 + 1):
                seen = set()
                for observation in frames[step]:
                    if observation["category_id"] != category_id:
                        continue
                    old = int(observation["track_id"])
                    if old in seen:
                        raise ValueError("Duplicate track annotations in a historical frame.")
                    seen.add(old)
                    if old not in tracks:
                        tracks[old] = _Track()
                    tracks[old].observe(step, observation)
            next_step = t0 + 1
            yield event, _score_event(tracks, frames[tq], event, seed)


def prepare(cache, event, seed):
    """Prepare all arm scores with the same prefix, masks and anonymous query order."""
    return next(prepare_many(cache, [event], seed))[1]


def self_check():
    """Run controlled mask-level edge cases through the production scorer and gate."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:4, 1:4] = True
    separate = np.zeros_like(mask)
    separate[5:8, 5:8] = True
    shifted = np.roll(mask, 1, axis=1)

    def observation(track_id, pixels):
        y, x = np.nonzero(pixels)
        x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
        h, w = pixels.shape
        box = [(x0 + x1) / (2 * w), (y0 + y1) / (2 * h), (x1 - x0) / w, (y1 - y0) / h]
        return dict(track_id=track_id, category_id=1, mask=pixels, box=box,
                    appearance=None, environment=None)

    history = [observation(7, mask)]
    cases = {
        "stationary_unique": ([observation(7, mask)], {7: 7}),
        "zero_overlap": ([observation(7, separate)], {7: "defer"}),
        "tied_candidates": ([observation(7, mask), observation(8, mask)], {7: "defer", 8: "defer"}),
        "two_candidates_one_id": ([observation(7, mask), observation(8, shifted)], {7: 7, 8: "defer"}),
    }
    event = {"video_id": 1, "category_id": 1, "t0": 0, "tq": 1}
    results = {}
    for name, (query, expected) in cases.items():
        arm = prepare({"videos": {1: {0: history, 1: query}}}, event, seed=0)["iou"]
        actual = dict(zip(arm.truth, decide(arm, tau_rec=0.4, margin=0.05, tau_new=0.2)))
        if actual != expected:
            raise RuntimeError(f"Boundary check {name} produced {actual!r}, expected {expected!r}.")
        results[name] = True
    return results
