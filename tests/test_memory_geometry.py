import math

import numpy as np

from dcrm.rfwm.injection.geometry import (
    arc_length,
    camera_intrinsics,
    constant_velocity_track,
    ego_to_track,
    ground_homography,
    relative_track,
    retime_schedule,
    sample_pose,
)


def _homography_point(K):
    height = 1.7
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    image_to_ground = np.array(
        [
            [height * fy / fx, 0.0, -height * fy * cx / fx],
            [0.0, 0.0, height * fy],
            [0.0, 1.0, -cy],
        ]
    )
    return np.linalg.inv(image_to_ground)


def test_camera_intrinsics_scale_with_the_image():
    small = camera_intrinsics(672, 384)
    full = camera_intrinsics(1920, 1080)
    assert math.isclose(full[0, 0], 1252.8131016774014 * 1.2, rel_tol=1e-9)
    assert math.isclose(small[0, 0] / full[0, 0], 672 / 1920, rel_tol=1e-9)
    assert math.isclose(small[1, 2] / full[1, 2], 384 / 1080, rel_tol=1e-9)


def test_identity_motion_gives_identity_homography():
    K = camera_intrinsics(672, 384)
    pose = np.array([0.0, 0.0, 0.0])
    H = ground_homography(pose, pose, K, 1.7)
    assert np.allclose(H / H[2, 2], np.eye(3), atol=1e-9)


def test_forward_motion_maps_a_fifteen_metre_point_to_ten_metres():
    K = camera_intrinsics(672, 384)
    height = 1.7
    ground_to_image = _homography_point(K)
    source = np.array([0.0, 0.0, 0.0])
    target = np.array([0.0, 5.0, 0.0])
    H = ground_homography(source, target, K, height)
    pixel = ground_to_image @ np.array([0.0, 15.0, 1.0])
    pixel = pixel[:2] / pixel[2]
    assert math.isclose(pixel[0], K[0, 2], abs_tol=1e-6)
    mapped = H @ np.array([pixel[0], pixel[1], 1.0])
    mapped = mapped[:2] / mapped[2]
    assert math.isclose(mapped[1], K[1, 2] + K[1, 1] * height / 10.0, abs_tol=1e-6)


def test_left_turn_moves_scene_content_to_the_right():
    K = camera_intrinsics(672, 384)
    H = ground_homography(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1]), K, 1.7)
    mapped = H @ np.array([K[0, 2], K[1, 2] + 20.0, 1.0])
    assert mapped[0] / mapped[2] > K[0, 2]


def test_relative_track_integrates_speed_along_heading():
    timestamps = np.arange(9) * 0.5
    track = relative_track(np.zeros(9), np.full(9, 10.0), timestamps)
    assert np.allclose(track[:, 1], np.arange(9) * 5.0, atol=1e-9)
    assert np.allclose(track[:, 0], 0.0, atol=1e-9)
    assert np.allclose(track[:, 2], 0.0, atol=1e-9)


def test_relative_track_turns_toward_negative_x():
    timestamps = np.arange(9) * 0.5
    yaw = np.linspace(0.0, 0.4, 9)
    track = relative_track(yaw, np.full(9, 10.0), timestamps)
    assert track[-1, 0] < -1.0
    assert math.isclose(track[-1, 2], 0.4, abs_tol=1e-9)


def test_ego_to_track_flips_the_lateral_axis():
    poses = np.array([[10.0, 2.0, 0.05], [20.0, 4.0, 0.1]])
    track = ego_to_track(poses, frames=3)
    assert np.allclose(track[0], 0.0)
    assert np.allclose(track[1], [-2.0, 10.0, 0.05])
    assert np.allclose(track[2], [-4.0, 20.0, 0.1])


def test_retime_is_identity_for_equal_tracks_and_clips_at_the_end():
    timestamps = np.arange(9) * 0.5
    slow = relative_track(np.zeros(9), np.full(9, 5.0), timestamps)
    fast = relative_track(np.zeros(9), np.full(9, 10.0), timestamps)
    assert np.allclose(retime_schedule(slow, slow), np.arange(9))
    tau = retime_schedule(slow, fast)
    assert np.allclose(tau[:4], np.arange(4) * 2.0)
    assert tau.max() == 8.0
    assert np.all(np.diff(tau) >= 0)


def test_constant_velocity_track_is_straight():
    timestamps = np.arange(9) * 0.5
    track = constant_velocity_track(timestamps, 12.0, frames=9)
    assert np.allclose(track[:, 0], 0.0)
    assert np.allclose(track[:, 2], 0.0)
    assert np.allclose(arc_length(track)[-1], 12.0 * 4.0)


def test_sample_pose_interpolates_and_wraps_yaw():
    track = np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.2], [0.0, 10.0, 0.4]])
    pose = sample_pose(track, 1.5)
    assert math.isclose(pose[1], 7.5)
    assert math.isclose(pose[2], 0.3)
    pose = sample_pose(track, 2.0)
    assert math.isclose(pose[2], 0.4)
