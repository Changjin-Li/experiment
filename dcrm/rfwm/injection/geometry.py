"""Geometry of a remembered clip: ego tracks, retiming and re-projection.

A remembered visit and the current one cover the same place but not the same four
seconds: the two traversals enter at slightly different poses and cover different
distances inside the clip, so frame ``j`` of the memory is not frame ``j`` of the
current visit.  Two operations remove that difference without touching the frozen
model:

* **retiming** -- resample the clip along its own arc length so memory frame ``j``
  covers the distance the current visit covers at ``j``;
* **re-projection** -- warp the road part of the retimed frame through the
  ground-plane homography induced by the two camera poses.

Both are pure geometry and live here so the data pipeline and the offline tools
share one implementation.  Image warping itself stays out of this module (it
needs OpenCV); only the homography is computed here.

Frames: ``track`` rows are ``[x right, z forward, yaw]`` in the clip's first ego
frame, with a positive yaw turning left (toward ``-x``) to match NAVSIM headings.
"""

from __future__ import annotations

import math

import numpy as np

# nuScenes CAM_FRONT intrinsics at 1600x900; NAVSIM stores 1920x1080 blobs, so
# both focal lengths and both principal-point coordinates scale by 1.2.
BASE_WIDTH, BASE_HEIGHT = 1600.0, 900.0
BASE_FX, BASE_FY = 1252.8131016774014, 1248.9934898567274
BASE_CX, BASE_CY = 826.99315, 481.26146


def camera_intrinsics(width: int, height: int) -> np.ndarray:
    """``CAM_FRONT`` intrinsics for an image of ``width`` x ``height`` pixels."""
    sx, sy = width / BASE_WIDTH, height / BASE_HEIGHT
    return np.array(
        [
            [BASE_FX * sx, 0.0, BASE_CX * sx],
            [0.0, BASE_FY * sy, BASE_CY * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def relative_track(yaw: np.ndarray, speed: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Track ``[x right, z forward, yaw]`` relative to the first frame.

    Positions come from integrating the speed along the heading rather than from
    differencing the poses: ego poses are float32 on a global grid of ~4e6 m, so a
    difference carries ~0.5 m of quantisation, while speed and heading are small
    numbers and stay precise.
    """
    yaw = np.asarray(yaw, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    track = np.zeros((len(yaw), 3), dtype=np.float64)
    for j in range(1, len(yaw)):
        dt = timestamps[j] - timestamps[j - 1]
        dyaw = math.atan2(math.sin(yaw[j] - yaw[j - 1]), math.cos(yaw[j] - yaw[j - 1]))
        mid = track[j - 1, 2] + 0.5 * dyaw
        step = 0.5 * (speed[j - 1] + speed[j]) * dt
        track[j, 0] = track[j - 1, 0] - step * math.sin(mid)
        track[j, 1] = track[j - 1, 1] + step * math.cos(mid)
        track[j, 2] = track[j - 1, 2] + dyaw
    return track


def ego_to_track(poses: np.ndarray, frames: int) -> np.ndarray:
    """Planner action ``[T, 3]`` (x forward, y left, heading) -> ``track`` rows."""
    poses = np.asarray(poses, dtype=np.float64)
    track = np.zeros((frames, 3), dtype=np.float64)
    count = min(len(poses), frames - 1)
    track[1 : count + 1, 0] = -poses[:count, 1]
    track[1 : count + 1, 1] = poses[:count, 0]
    track[1 : count + 1, 2] = poses[:count, 2]
    return track


def constant_velocity_track(timestamps: np.ndarray, speed: float, frames: int) -> np.ndarray:
    """Straight-line extrapolation: the future-free lower bound on geometry."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    track = np.zeros((frames, 3), dtype=np.float64)
    track[1:, 1] = speed * (timestamps[1:frames] - timestamps[0])
    return track


def arc_length(track: np.ndarray) -> np.ndarray:
    step = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(step)])


def retime_schedule(source_track: np.ndarray, target_track: np.ndarray) -> np.ndarray:
    """Source time in the memory clip for each target frame (arc-length match)."""
    source = arc_length(source_track)
    target = arc_length(target_track)
    tau = np.interp(target, source, np.arange(len(source), dtype=np.float64))
    return np.clip(tau, 0.0, len(source) - 1.0)


def sample_pose(track: np.ndarray, tau: float) -> np.ndarray:
    """Pose of the memory clip at fractional time ``tau`` (linear, wrapping yaw)."""
    low = int(math.floor(tau))
    high = min(low + 1, len(track) - 1)
    weight = tau - low
    pose = (1.0 - weight) * track[low] + weight * track[high]
    dyaw = math.atan2(
        math.sin(track[high, 2] - track[low, 2]), math.cos(track[high, 2] - track[low, 2])
    )
    pose[2] = track[low, 2] + weight * dyaw
    return pose


def ground_homography(
    source_pose: np.ndarray, target_pose: np.ndarray, intrinsics: np.ndarray, height: float
) -> np.ndarray:
    """Homography from the source image to the target image through the road plane.

    Both cameras are the same forward camera on an ego vehicle, ``height`` metres
    above the road, so the same pixel -> road-plane mapping applies to either and
    the relative pose is a rigid motion on that plane.
    """
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    image_to_ground = np.array(
        [
            [height * fy / fx, 0.0, -height * fy * cx / fx],
            [0.0, 0.0, height * fy],
            [0.0, 1.0, -cy],
        ],
        dtype=np.float64,
    )
    ground_to_image = np.linalg.inv(image_to_ground)
    theta_m, theta_t = source_pose[2], target_pose[2]
    to_world = np.array(
        [
            [math.cos(theta_m), -math.sin(theta_m), source_pose[0]],
            [math.sin(theta_m), math.cos(theta_m), source_pose[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    to_target = np.array(
        [
            [math.cos(theta_t), math.sin(theta_t), 0.0],
            [-math.sin(theta_t), math.cos(theta_t), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    to_target[0, 2] = -(to_target[0, 0] * target_pose[0] + to_target[0, 1] * target_pose[1])
    to_target[1, 2] = -(to_target[1, 0] * target_pose[0] + to_target[1, 1] * target_pose[1])
    return ground_to_image @ to_target @ to_world @ image_to_ground
