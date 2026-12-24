import os
import socket
import sys
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from goata import pose
from goata.laws import score_walk
from goata.track import LEFT_FOOT_INDEX, LEFT_HIP, LEFT_KNEE, N_LANDMARKS
from tests.synth import synth_walk


def test_rotate_frame():
    frame = np.arange(6).reshape(2, 3)
    rotated = pose.rotate_frame(frame, 90)
    np.testing.assert_array_equal(rotated, [[2, 5], [1, 4], [0, 3]])
    np.testing.assert_array_equal(pose.rotate_frame(rotated, -90), frame)
    np.testing.assert_array_equal(pose.rotate_frame(frame, 270), pose.rotate_frame(frame, -90))
    np.testing.assert_array_equal(pose.rotate_frame(frame, 180), [[5, 4, 3], [2, 1, 0]])
    np.testing.assert_array_equal(pose.rotate_frame(frame, 0), frame)
    assert rotated.flags.c_contiguous
    for unsupported in (45, -180):
        with pytest.raises(ValueError):
            pose.rotate_frame(frame, unsupported)


@pytest.mark.parametrize(('rotation', 'quarter_turns'), [(-90, -1), (-180, 2), (45, None)])
def test_read_frames_preserves_vfr_and_applies_display_rotation(monkeypatch, rotation, quarter_turns):
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    video = Path('portrait.MOV')
    stream = object()
    start_pts = 2**60

    def to_ndarray(*, format):
        assert format == 'rgb24'
        return rgb

    def decode(selected_stream):
        assert selected_stream is stream
        for offset in (0, 29, 91):
            yield SimpleNamespace(
                pts=start_pts + offset, time_base=Fraction(1, 1000),
                rotation=rotation, to_ndarray=to_ndarray,
            )

    def open_video(path):
        assert Path(path) == video
        return nullcontext(SimpleNamespace(streams=SimpleNamespace(video=[stream]), decode=decode))

    monkeypatch.setattr(pose.av, 'open', open_video)
    if quarter_turns is None:
        with pytest.raises(ValueError, match="Unsupported display rotation: 45"):
            list(pose.read_frames(video))
        return
    frames = list(pose.read_frames(video))
    np.testing.assert_array_equal([t for t, _ in frames], [0.0, 0.029, 0.091])
    for _, upright in frames:
        np.testing.assert_array_equal(upright, np.rot90(rgb, quarter_turns))
        assert upright.dtype == np.uint8 and upright.flags.c_contiguous


def test_unreadable_video_suggests_h264(tmp_path):
    video = tmp_path / 'broken.MOV'
    video.write_bytes(b'not a video')
    with pytest.raises(ValueError, match=r"Can't read broken\.MOV: re-export it as H\.264"):
        list(pose.read_frames(video))


def test_missing_video_reports_path_without_h264_guidance(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.mov"):
        list(pose.read_frames(tmp_path / "missing.mov"))


def test_ensure_model_retries_failed_download_and_reuses_cache(monkeypatch, tmp_path):
    models_dir = tmp_path / 'models'
    downloads = []

    def download(url, destination):
        assert url == pose.MODEL_URL
        downloads.append(destination)
        Path(destination).write_bytes(b'model bytes')
        if len(downloads) == 1:
            raise OSError('connection lost')

    monkeypatch.setattr(pose, 'urlretrieve', download)
    monkeypatch.setattr(pose, 'MODEL_SHA256', sha256(b'model bytes').hexdigest())
    with pytest.raises(OSError, match='connection lost'):
        pose.ensure_model(models_dir)
    assert list(models_dir.iterdir()) == []
    path = pose.ensure_model(models_dir)
    assert path == models_dir / 'pose_landmarker_full.task'
    assert path.read_bytes() == b'model bytes'
    assert pose.ensure_model(models_dir) == path
    assert len(downloads) == 2


def test_ensure_model_rejects_an_unexpected_download_but_keeps_a_cached_model(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pose, 'urlretrieve', lambda url, destination: Path(destination).write_bytes(b'other model'))
    with pytest.raises(ValueError, match='Run the command again.*update GoataWoataML'):
        pose.ensure_model(tmp_path)
    assert list(tmp_path.iterdir()) == []

    cached = tmp_path / 'pose_landmarker_full.task'
    cached.write_bytes(b'my own model')
    assert pose.ensure_model(tmp_path) == cached
    assert cached.read_bytes() == b'my own model'


def test_phone_build_uses_the_same_model():
    workflow = Path(__file__).parents[1] / '.github' / 'workflows' / 'ios.yml'
    text = workflow.read_text(encoding='utf-8')
    assert pose.MODEL_URL in text and pose.MODEL_SHA256 in text


def test_extract_raw_preserves_timestamps_and_missing_rows(monkeypatch):
    times = [0.0, 0.0004, 0.0004, 0.041]
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    model = Path('pose_landmarker_full.task')
    monkeypatch.setattr(pose, 'read_frames', lambda _: iter((t, rgb) for t in times))
    world = [SimpleNamespace(x=i, y=i + 1, z=i + 2) for i in range(N_LANDMARKS)]
    image = [SimpleNamespace(x=0.1, y=0.2, visibility=0.75) for _ in world]
    found = SimpleNamespace(pose_world_landmarks=[world], pose_landmarks=[image])
    missing = SimpleNamespace(pose_world_landmarks=[], pose_landmarks=[])
    responses = iter([found, missing, missing, found])
    timestamps = []
    previews = []

    def detect(frame, timestamp):
        np.testing.assert_array_equal(frame.numpy_view(), rgb)
        timestamps.append(timestamp)
        return next(responses)

    def create(options):
        assert options.base_options.model_asset_path == str(model)
        assert options.running_mode == pose.vision.RunningMode.VIDEO
        assert options.num_poses == 1
        return nullcontext(SimpleNamespace(detect_for_video=detect))

    monkeypatch.setattr(pose.vision.PoseLandmarker, 'create_from_options', create)

    def preview(t, frame, landmarks):
        previews.append((t, frame, landmarks))
        if landmarks is not None:
            np.testing.assert_allclose(landmarks[1], [0.1, 0.2])
            landmarks[:] = 999  # A preview may scale points to pixel coordinates.

    raw = pose.extract_raw(Path('walk.mov'), model, preview)
    assert timestamps == [0, 1, 2, 41]
    assert raw.t.dtype == np.float64
    np.testing.assert_array_equal(raw.t, times)
    assert raw.world.shape == (4, 33, 3)
    assert raw.image.shape == (4, 33, 2)
    assert raw.visibility.shape == (4, 33)
    for values in (raw.world, raw.image, raw.visibility):
        assert np.isnan(values[1:3]).all()
    np.testing.assert_array_equal(raw.world[3, 1], [1, 2, 3])
    np.testing.assert_allclose(raw.image[0, 1], [0.1, 0.2])
    assert raw.visibility[0, 1] == 0.75
    assert [t for t, _, _ in previews] == times
    assert all(frame is rgb for _, frame, _ in previews)
    assert previews[1][2] is None and previews[2][2] is None
    assert (previews[0][2] == 999).all()


@pytest.mark.parametrize(('height', 'width'), [(720, 1280), (1280, 720)])
def test_extract_raw_stores_the_upright_shape(monkeypatch, height, width):
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    monkeypatch.setattr(pose, 'read_frames', lambda _: iter((n / 30, rgb) for n in range(3)))
    missing = SimpleNamespace(pose_world_landmarks=[], pose_landmarks=[])
    landmarker = SimpleNamespace(detect_for_video=lambda frame, timestamp: missing)
    monkeypatch.setattr(
        pose.vision.PoseLandmarker, 'create_from_options', lambda _: nullcontext(landmarker))

    raw = pose.extract_raw(Path('walk.mov'), Path('pose_landmarker_full.task'))

    assert raw.aspect == width / height
    assert raw.roll.dtype == np.float32
    np.testing.assert_array_equal(raw.roll, np.zeros(3))


@pytest.mark.skipif(
    sys.platform != 'win32' or not Path('models/pose_landmarker_full.task').is_file(),
    reason='needs Windows and the downloaded pose model',
)
def test_mediapipe_statistics_go_to_the_dead_proxy(monkeypatch):
    # A listener stands in for the dead proxy, so a MediaPipe that sends another way fails here.
    requests = []
    with socket.create_server(('127.0.0.1', 0)) as proxy:
        proxy.settimeout(10)

        def refuse():
            client, _ = proxy.accept()
            with client:
                requests.append(client.recv(1024).split(b'\r\n')[0])
                client.sendall(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n')

        listener = Thread(target=refuse, daemon=True)
        listener.start()
        monkeypatch.setattr(pose, 'DEAD_PROXY', f'127.0.0.1:{proxy.getsockname()[1]}')
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        monkeypatch.setattr(pose, 'read_frames', lambda _: iter((n / 30, rgb) for n in range(3)))
        pose.extract_raw(Path('walk.mov'), Path('models/pose_landmarker_full.task'))
        listener.join(10)
    assert requests == [b'CONNECT play.googleapis.com:443 HTTP/1.0']


def test_clean_fills_the_tilt_across_a_short_gap_only_where_it_is_missing():
    track = synth_walk(aspect=16 / 9)
    track.roll = np.linspace(0, 0.2, len(track), dtype=np.float32)
    expected = track.roll.copy()
    track.world[40:44] = track.image[40:44] = track.visibility[40:44] = np.nan
    track.roll[40:43] = np.nan
    expected[43] = track.roll[43] = 0.5  # Known, so it stays.
    source = track.roll.copy()

    cleaned, = pose.clean(track)

    np.testing.assert_allclose(cleaned.roll, expected, atol=1e-6)
    assert cleaned.roll.dtype == np.float32 and cleaned.aspect == 16 / 9
    np.testing.assert_array_equal(track.roll, source)


def test_low_visibility_becomes_nan_without_changing_source():
    track = synth_walk()
    foot = LEFT_FOOT_INDEX
    track.visibility[:, foot] = 0.2
    track.visibility[30, LEFT_HIP] = np.nan
    track.visibility[30, 0] = 0.2
    source = [values.copy() for values in (track.t, track.world, track.image, track.visibility)]

    cleaned, = pose.clean(track)
    assert np.isnan(cleaned.world[:, foot]).all()
    assert np.isnan(cleaned.image[:, foot]).all()
    np.testing.assert_array_equal(cleaned.t, track.t)
    for values, original in zip((track.t, track.world, track.image, track.visibility), source):
        np.testing.assert_array_equal(values, original)


def test_cropped_feet_cannot_be_scored_even_with_high_visibility():
    track = synth_walk(n_steps=16, turn_to_yaw=90)
    track.image[:, 29:33, 1] = 1.15  # Heels and toes below the image, ankles visible.

    cleaned, = pose.clean(track)
    scores = score_walk(cleaned)
    assert 14 <= scores.n_contacts <= 16  # a turn may lose up to two steps
    assert scores.laws['narrow_base'].score is not None
    for name in ('straight_feet', 'heel_away', 'ankle_collapse'):
        result = scores.laws[name]
        assert result.score is None and result.measurement is None
        assert result.reason == 'feet not visible'


def test_clean_rejects_offscreen_points_before_smoothing_but_keeps_image_edges():
    track = synth_walk()
    track.image[20:24, LEFT_FOOT_INDEX] = [(0, 1), (-0.01, 0.5), (1.01, 0.5), (1, 0)]

    cleaned, = pose.clean(track)
    for array in (cleaned.world, cleaned.image):
        assert np.isnan(array[21:23, LEFT_FOOT_INDEX]).all()
        assert np.isfinite(array[[20, 23], LEFT_FOOT_INDEX]).all()


def test_short_gap_interpolates_with_actual_times_and_keeps_missing_landmarks():
    track = synth_walk()
    track.t[30] += 0.015
    track.world[30:36] = np.nan
    track.image[30:36] = np.nan
    track.world[29, LEFT_FOOT_INDEX] = np.nan
    track.image[29, LEFT_FOOT_INDEX] = np.nan
    track.world[40, LEFT_FOOT_INDEX] = np.nan
    track.image[40, LEFT_FOOT_INDEX] = np.nan

    interpolated, = pose.clean(track, smooth_s=0)
    smoothed, = pose.clean(track)
    weight = (track.t[30] - track.t[29]) / (track.t[36] - track.t[29])
    for original, filled, averaged in (
        (track.world, interpolated.world, smoothed.world),
        (track.image, interpolated.image, smoothed.image),
    ):
        expected_hip = (1 - weight) * original[29, LEFT_HIP] + weight * original[36, LEFT_HIP]
        np.testing.assert_allclose(filled[30, LEFT_HIP], expected_hip)
        assert np.isfinite(averaged[:, LEFT_HIP]).all()
        assert np.isnan(averaged[29:36, LEFT_FOOT_INDEX]).all()
        assert np.isnan(averaged[40, LEFT_FOOT_INDEX]).all()


def test_smoothing_is_centered_in_seconds_and_ignores_nan_neighbors():
    track = synth_walk()
    track.t[29:32] = [0.96, 1.0, 1.06]
    track.world[:, LEFT_FOOT_INDEX] = 0
    track.world[29, LEFT_FOOT_INDEX] = np.nan
    track.world[30, LEFT_FOOT_INDEX] = 2
    track.world[31, LEFT_FOOT_INDEX] = 100
    cleaned, = pose.clean(track, smooth_s=0.1)
    np.testing.assert_allclose(cleaned.world[30, LEFT_FOOT_INDEX], [2, 2, 2])
    assert np.isnan(cleaned.world[29, LEFT_FOOT_INDEX]).all()


def test_long_hip_gaps_split_and_short_pieces_drop():
    track = synth_walk(n_steps=20, turn_to_yaw=90)
    track.world[:3, LEFT_HIP] = np.nan
    track.world[90:120, LEFT_HIP] = np.nan
    track.world[-60:-30, LEFT_HIP] = np.nan
    first, second = pose.clean(track)
    np.testing.assert_array_equal(first.t, track.t[3:90])
    np.testing.assert_array_equal(second.t, track.t[120:-60])
    assert first.duration >= 2.0 and second.duration >= 2.0


def test_hip_gap_at_maximum_duration_is_interpolated():
    track = synth_walk(n_steps=16, fps=60)
    track.world[233:248, LEFT_HIP] = np.nan  # 15 frames, exactly 0.25 s.

    cleaned, = pose.clean(track)
    np.testing.assert_array_equal(cleaned.t, track.t)
    assert np.isfinite(cleaned.world[:, LEFT_HIP]).all()


def test_track_at_minimum_duration_is_kept():
    track = synth_walk(fps=60).slice(62, 183)  # 120 intervals, exactly 2 s.

    cleaned, = pose.clean(track)
    np.testing.assert_array_equal(cleaned.t, track.t)


@pytest.mark.parametrize(('center', 'edge'), [(59, 62), (62, 59)])
def test_smoothing_includes_samples_at_both_window_edges(center, edge):
    track = synth_walk(fps=60)
    track.world[:, LEFT_KNEE, 0] = 0
    track.world[edge, LEFT_KNEE, 0] = 0.07

    cleaned, = pose.clean(track)
    assert cleaned.world[center, LEFT_KNEE, 0] == pytest.approx(0.01)  # 7 samples.


@pytest.mark.parametrize('first_missing', [False, True])
def test_clean_selects_one_tracked_row_per_time_before_scoring(first_missing):
    track = synth_walk(n_steps=16, fps=60)
    track.t[31] = track.t[30]
    if first_missing:
        track.world[30, LEFT_HIP] = np.nan
    source_times = track.t.copy()
    source_world = track.world.copy()
    retained = 31 if first_missing else 30
    dropped = 30 if first_missing else 31

    cleaned, = pose.clean(track, smooth_s=0)
    assert score_walk(cleaned).n_contacts >= 4
    np.testing.assert_array_equal(cleaned.t, np.delete(source_times, dropped))
    np.testing.assert_array_equal(cleaned.world[30], source_world[retained])
    np.testing.assert_array_equal(track.t, source_times)
    np.testing.assert_array_equal(track.world, source_world)


def test_clean_keeps_the_tilt_with_its_rows():
    track = synth_walk()
    track.roll = np.linspace(0, 0.2, len(track), dtype=np.float32)
    expected, = pose.clean(track)
    order = np.arange(len(track))
    order[[20, 30]] = order[[30, 20]]
    order = np.insert(order, 50, 0)
    shuffled = replace(
        track, t=track.t[order], world=track.world[order], image=track.image[order],
        visibility=track.visibility[order], roll=track.roll[order],
    )

    actual, = pose.clean(shuffled)
    np.testing.assert_array_equal(actual.t, expected.t)
    np.testing.assert_array_equal(actual.world, expected.world)
    np.testing.assert_array_equal(actual.roll, expected.roll)
    assert score_walk(actual) == score_walk(expected)


def test_no_person_or_brief_detection_produces_no_walk():
    track = synth_walk()
    track.world[:] = np.nan
    assert pose.clean(track) == []
    assert pose.clean(track.slice(0, 0)) == []
    track.world[40:50] = 0
    assert pose.clean(track) == []


@pytest.mark.skipif(not os.environ.get('GOATA_SAMPLE_VIDEO'), reason='set GOATA_SAMPLE_VIDEO to a local walking clip')
def test_real_video_smoke():
    raw = pose.extract_raw(Path(os.environ['GOATA_SAMPLE_VIDEO']), pose.ensure_model(Path('models')))
    assert raw.world.shape[1:] == (33, 3) and len(pose.clean(raw)) >= 1
