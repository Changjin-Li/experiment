"""Build causal dynamic-agent tokens and future-agent labels for HiMeFlow."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from memwam.data.navsim import yaw_from_quaternion
from memwam.experiments.config import apply_defaults
from memwam.memflow.action.himeflow import (
    AGENT_COUNT,
    AGENT_FEATURE_DIM,
    FUTURE_AGENT_COUNT,
    FUTURE_AGENT_FEATURE_DIM,
    HORIZON,
)
from memwam.paths import navsim_split_dirs


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve(value: str) -> str:
    if not value or os.path.isabs(value):
        return value
    return os.path.join(REPO_ROOT, value)


def wrap_angle(values: np.ndarray) -> np.ndarray:
    return (values + np.pi) % (2.0 * np.pi) - np.pi


def ego_pose(frame: dict) -> tuple[float, float, float]:
    translation = np.asarray(
        frame.get("ego2global_translation", [0.0, 0.0, 0.0]),
        dtype=np.float64,
    )
    rotation = frame.get("ego2global_rotation", [1.0, 0.0, 0.0, 0.0])
    yaw = yaw_from_quaternion(rotation)
    return float(translation[0]), float(translation[1]), float(yaw)


def agent_boxes(frame: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    anns = frame.get("anns") or {}
    boxes = np.asarray(anns.get("gt_boxes", []), dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[0] == 0:
        return (
            np.zeros((0, 7), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
            np.asarray([], dtype=object),
        )
    boxes = boxes[:, :7]
    velocities = np.asarray(
        anns.get("gt_velocity_3d", np.zeros((len(boxes), 3))),
        dtype=np.float64,
    )
    if velocities.shape[0] != len(boxes):
        velocities = np.zeros((len(boxes), 3), dtype=np.float64)
    names = np.asarray(
        anns.get("gt_names", ["unknown"] * len(boxes)), dtype=object
    )
    return boxes, velocities[:, :2], names


def local_agents(frame: dict) -> dict[str, np.ndarray]:
    """Read annotations already expressed in the frame's ego frame."""
    boxes, velocities, names = agent_boxes(frame)
    if len(boxes) == 0:
        return {
            "forward": np.zeros(0),
            "left": np.zeros(0),
            "vf": np.zeros(0),
            "vl": np.zeros(0),
            "heading": np.zeros(0),
            "length": np.zeros(0),
            "width": np.zeros(0),
            "class": np.zeros(0, dtype=np.int64),
        }
    heading = np.arctan2(
        np.sin(boxes[:, 6]), np.cos(boxes[:, 6])
    )
    class_ids = np.zeros(len(boxes), dtype=np.int64)
    for index, name in enumerate(names):
        value = str(name).lower()
        if any(
            token in value
            for token in ("pedestrian", "bicycle", "motorcycle", "cyclist")
        ):
            class_ids[index] = 1
        elif any(
            token in value
            for token in ("vehicle", "car", "truck", "bus", "trailer")
        ):
            class_ids[index] = 0
        else:
            class_ids[index] = 2
    return {
        "forward": boxes[:, 0].astype(np.float64),
        "left": boxes[:, 1].astype(np.float64),
        "vf": velocities[:, 0].astype(np.float64),
        "vl": velocities[:, 1].astype(np.float64),
        "heading": heading,
        "length": boxes[:, 3],
        "width": boxes[:, 4],
        "class": class_ids,
    }


def transform_agents(
    frame: dict,
    origin_xy_yaw: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    """Express a frame's ego-local agents in the origin ego frame."""
    local = local_agents(frame)
    if len(local["forward"]) == 0:
        return local
    origin_x, origin_y, origin_yaw = origin_xy_yaw
    frame_x, frame_y, frame_yaw = ego_pose(frame)
    dx = frame_x - origin_x
    dy = frame_y - origin_y
    cos_origin = np.cos(origin_yaw)
    sin_origin = np.sin(origin_yaw)
    ego_forward = cos_origin * dx + sin_origin * dy
    ego_left = -sin_origin * dx + cos_origin * dy
    relative_yaw = wrap_angle(frame_yaw - origin_yaw)
    cos_relative = np.cos(relative_yaw)
    sin_relative = np.sin(relative_yaw)
    forward = (
        ego_forward
        + cos_relative * local["forward"]
        - sin_relative * local["left"]
    )
    left = (
        ego_left
        + sin_relative * local["forward"]
        + cos_relative * local["left"]
    )
    vf = (
        cos_relative * local["vf"] - sin_relative * local["vl"]
    )
    vl = (
        sin_relative * local["vf"] + cos_relative * local["vl"]
    )
    heading = wrap_angle(local["heading"] + relative_yaw)
    return {
        "forward": forward,
        "left": left,
        "vf": vf,
        "vl": vl,
        "heading": heading,
        "length": local["length"],
        "width": local["width"],
        "class": local["class"],
    }


def feature_vector(agent: dict, index: int, distance: float) -> list[float]:
    class_id = int(agent["class"][index])
    return [
        float(agent["forward"][index]) / 50.0,
        float(agent["left"][index]) / 25.0,
        float(agent["vf"][index]) / 15.0,
        float(agent["vl"][index]) / 15.0,
        float(agent["heading"][index]) / np.pi,
        float(agent["length"][index]) / 5.0,
        float(agent["width"][index]) / 2.5,
        float(distance) / 50.0,
        1.0 if class_id == 0 else 0.0,
        1.0 if class_id == 1 else 0.0,
        1.0 if class_id == 2 else 0.0,
    ]


def extract_current_agents(
    frame: dict,
    agent_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.zeros((agent_count, AGENT_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros(agent_count, dtype=bool)
    pose = ego_pose(frame)
    transformed = transform_agents(frame, pose)
    if len(transformed["forward"]) == 0:
        return features, mask
    distance = np.hypot(transformed["forward"], transformed["left"])
    keep = np.flatnonzero(
        (distance > 0.5) & (distance < 100.0) & (transformed["forward"] > -30.0)
    )
    if len(keep) == 0:
        return features, mask
    order = keep[np.argsort(distance[keep])][:agent_count]
    for slot, index in enumerate(order):
        features[slot] = feature_vector(
            transformed, int(index), float(distance[index])
        )
        mask[slot] = True
    return features, mask


def extract_future_agents(
    frames: list[dict],
    current_index: int,
    agent_count: int,
    future_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    outputs = np.zeros(
        (future_steps, agent_count, FUTURE_AGENT_FEATURE_DIM),
        dtype=np.float32,
    )
    mask = np.zeros((future_steps, agent_count), dtype=bool)
    current_frame = frames[current_index]
    origin_x, origin_y, origin_yaw = ego_pose(current_frame)
    cos_yaw = np.cos(origin_yaw)
    sin_yaw = np.sin(origin_yaw)
    for step in range(1, future_steps + 1):
        future_index = current_index + step
        if future_index >= len(frames):
            break
        future_frame = frames[future_index]
        transformed = transform_agents(
            future_frame, (origin_x, origin_y, origin_yaw)
        )
        if len(transformed["forward"]) == 0:
            continue
        future_x, future_y, _ = ego_pose(future_frame)
        dx = future_x - origin_x
        dy = future_y - origin_y
        ego_f = cos_yaw * dx + sin_yaw * dy
        ego_l = -sin_yaw * dx + cos_yaw * dy
        distance = np.hypot(
            transformed["forward"] - ego_f,
            transformed["left"] - ego_l,
        )
        keep = np.flatnonzero(distance < 100.0)
        if len(keep) == 0:
            continue
        order = keep[np.argsort(distance[keep])][:agent_count]
        for slot, index in enumerate(order):
            outputs[step - 1, slot, 0] = transformed["forward"][index]
            outputs[step - 1, slot, 1] = transformed["left"][index]
            outputs[step - 1, slot, 2] = transformed["vf"][index]
            outputs[step - 1, slot, 3] = transformed["vl"][index]
            outputs[step - 1, slot, 4] = max(
                float(transformed["length"][index]),
                float(transformed["width"][index]),
            ) / 2.0
            outputs[step - 1, slot, 5] = transformed["heading"][index]
            mask[step - 1, slot] = True
    return outputs, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--split", choices=("trainval", "navtest"), default="trainval"
    )
    parser.add_argument("--packed_cache", default="outputs/memflow/packed_cache")
    parser.add_argument(
        "--records", default="outputs/memflow/navtest_records.json"
    )
    parser.add_argument("--navsim_logs", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--agent_count", type=int, default=AGENT_COUNT)
    parser.add_argument(
        "--future_agent_count", type=int, default=FUTURE_AGENT_COUNT
    )
    parser.add_argument("--future_steps", type=int, default=HORIZON)
    parser.add_argument("--with_future", type=int, default=1)
    args = parser.parse_args()
    if args.config:
        apply_defaults(parser, args.config)
        args = parser.parse_args()
    if not args.out:
        raise ValueError("--out or config out is required")
    for name in ("packed_cache", "records", "navsim_logs", "out"):
        setattr(args, name, resolve(getattr(args, name)))
    if not args.navsim_logs:
        args.navsim_logs = navsim_split_dirs(args.split)[0]
    if args.split == "trainval":
        with open(
            os.path.join(args.packed_cache, "meta.json"),
            "r",
            encoding="utf-8",
        ) as handle:
            meta = json.load(handle)
        records = meta["records"]
    else:
        with open(args.records, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records = payload.get("records", payload) if isinstance(payload, dict) else payload
    tokens = [str(record["token"]) for record in records]
    logs = [str(record.get("log", "")) for record in records]
    groups: dict[str, list[tuple[int, str]]] = {}
    for row, (token, log_name) in enumerate(zip(tokens, logs)):
        groups.setdefault(log_name, []).append((row, token))
    count = len(tokens)
    agent_features = np.zeros(
        (count, int(args.agent_count), AGENT_FEATURE_DIM), dtype=np.float32
    )
    agent_mask = np.zeros((count, int(args.agent_count)), dtype=bool)
    with_future = bool(int(args.with_future))
    future_features = np.zeros(
        (
            count,
            int(args.future_steps),
            int(args.future_agent_count),
            FUTURE_AGENT_FEATURE_DIM,
        ),
        dtype=np.float32,
    )
    future_mask = np.zeros(
        (count, int(args.future_steps), int(args.future_agent_count)),
        dtype=bool,
    )
    started = time.time()
    matched = 0
    logs_done = 0
    for log_name, items in groups.items():
        path = os.path.join(args.navsim_logs, f"{log_name}.pkl")
        if not os.path.isfile(path):
            log(f"missing log pickle: {log_name}")
            continue
        with open(path, "rb") as handle:
            frames = pickle.load(handle)
        token_index = {
            str(frame.get("token", "")): index
            for index, frame in enumerate(frames)
        }
        for row, token in items:
            index = token_index.get(token)
            if index is None:
                continue
            features, mask = extract_current_agents(
                frames[index], int(args.agent_count)
            )
            agent_features[row] = features
            agent_mask[row] = mask
            if with_future:
                future, future_ok = extract_future_agents(
                    frames,
                    index,
                    int(args.future_agent_count),
                    int(args.future_steps),
                )
                future_features[row] = future
                future_mask[row] = future_ok
            matched += 1
        logs_done += 1
        if logs_done % 5 == 0 or logs_done == len(groups):
            log(
                f"logs={logs_done}/{len(groups)} matched={matched}/{count} "
                f"elapsed={time.time() - started:.0f}s"
            )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "tokens": np.asarray(tokens),
        "agent_features": agent_features,
        "agent_mask": agent_mask,
    }
    if with_future:
        payload["future_agents"] = future_features
        payload["future_mask"] = future_mask
    np.savez(args.out, **payload)
    log(f"wrote {args.out} matched={matched}/{count}")


if __name__ == "__main__":
    main()
