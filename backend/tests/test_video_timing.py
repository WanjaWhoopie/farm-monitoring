"""Video timing: real-time sampling for the behaviour model, playback time for the overlay.

The research clips claim 30 fps but were captured at ~6.04 fps. Features are computed in real
seconds, so a mislabelled file must be sampled at the real rate (PIGSENSE_SOURCE_FPS=6.04).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from custom_models import vision_model as vm


def make_video(path, fps, frames):
    """Writes a tiny test video (64x48, one grey level per frame) and returns its path.

    Args:
        path: Where to write the file.
        fps: Frame rate to store in the file.
        frames: Number of frames.
    """
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i % 255, np.uint8))
    writer.release()
    return path


def test_default_trusts_the_file_frame_rate(tmp_path, monkeypatch):
    monkeypatch.delenv("PIGSENSE_SOURCE_FPS", raising=False)
    path = make_video(tmp_path / "v.mp4", 30, 90)
    fps, source, file_fps = vm._video_timing(path)
    assert fps == pytest.approx(30) and source == "file" and file_fps == pytest.approx(30)
    samples = list(vm._sample_frames(path, vm.SAMPLE_HZ, fps, file_fps))
    assert len(samples) == 6                       # every 15th frame of 90
    assert samples[1][0] == pytest.approx(0.5)     # real seconds between samples
    assert samples[1][0] == pytest.approx(samples[1][1])


def test_override_samples_in_real_time_but_overlay_stays_in_playback_time(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGSENSE_SOURCE_FPS", "6.04")
    path = make_video(tmp_path / "v.mp4", 30, 90)   # file says 30 fps, truth is 6.04
    fps, source, file_fps = vm._video_timing(path)
    assert fps == pytest.approx(6.04) and "override" in source and file_fps == pytest.approx(30)
    samples = list(vm._sample_frames(path, vm.SAMPLE_HZ, fps, file_fps))
    assert len(samples) == 30                       # every 3rd frame of 90
    real, playback, _ = samples[1]
    assert real == pytest.approx(3 / 6.04)          # ~0.5 real seconds apart, as trained
    assert playback == pytest.approx(3 / 30)        # where the browser's playhead is
    assert samples[-1][0] / samples[-1][1] == pytest.approx(30 / 6.04)   # real clock runs ~5x ahead of the playhead


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "1000"])
def test_bad_override_is_rejected_not_ignored(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("PIGSENSE_SOURCE_FPS", bad)
    with pytest.raises(ValueError, match="PIGSENSE_SOURCE_FPS"):
        vm._video_timing(make_video(tmp_path / "v.mp4", 30, 30))


def test_frame_rate_chosen_for_the_upload_beats_the_env_setting_and_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PIGSENSE_SOURCE_FPS", "12")
    path = make_video(tmp_path / "v.mp4", 30, 30)
    fps, source, file_fps = vm._video_timing(path, requested=6.04)
    assert fps == pytest.approx(6.04) and source == "set for this upload" and file_fps == pytest.approx(30)
    assert vm._video_timing(path)[0] == pytest.approx(12)          # env setting when nothing is chosen
    monkeypatch.delenv("PIGSENSE_SOURCE_FPS")
    assert vm._video_timing(path)[1] == "file"


def test_bad_frame_rate_for_the_upload_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Frame rate"):
        vm._video_timing(make_video(tmp_path / "v.mp4", 30, 30), requested=1000)


BROWSER_WEBM = Path(__file__).parent / "assets" / "browser_recording.webm"  # a real Chrome MediaRecorder file


def test_browser_recording_is_sampled_by_timestamp_not_by_the_1000_fps_header(monkeypatch):
    """Chrome writes 1000 fps into a MediaRecorder .webm. Counting frames would keep 1 frame in 500."""
    monkeypatch.delenv("PIGSENSE_SOURCE_FPS", raising=False)
    fps, source, file_fps = vm._video_timing(BROWSER_WEBM)
    assert file_fps == pytest.approx(1000) and source == vm.TIMESTAMP_SOURCE
    assert 1 < fps < 100                                  # measured from the timestamps, not the header
    samples = list(vm._sample_frames(BROWSER_WEBM, vm.SAMPLE_HZ, fps, file_fps, by_time=True))
    times = [s[0] for s in samples]
    assert len(samples) >= 8 and times == sorted(times)   # the whole recording, not one frame
    assert all(b - a >= 0.45 for a, b in zip(times, times[1:]))   # about 2 samples per real second at most
    assert all(s[0] == s[1] for s in samples)             # overlay time = real time for these files
    assert len(list(vm._sample_frames(BROWSER_WEBM, vm.SAMPLE_HZ, 1000, 1000))) == 1   # what the old logic did


def test_a_chosen_frame_rate_still_wins_over_timestamps(monkeypatch):
    monkeypatch.delenv("PIGSENSE_SOURCE_FPS", raising=False)
    fps, source, _ = vm._video_timing(BROWSER_WEBM, requested=15)
    assert fps == 15 and source == "set for this upload"


def test_by_time_sampling_on_a_normal_file_gives_two_samples_per_second(tmp_path):
    path = make_video(tmp_path / "v.mp4", 30, 90)         # 3 s
    samples = list(vm._sample_frames(path, vm.SAMPLE_HZ, 30, 30, by_time=True))
    assert [round(s[0], 2) for s in samples] == pytest.approx([0, 0.5, 1.0, 1.5, 2.0, 2.5], abs=0.04)


def test_the_browser_recording_goes_through_the_whole_video_analysis(monkeypatch, tmp_path):
    monkeypatch.delenv("PIGSENSE_SOURCE_FPS", raising=False)
    monkeypatch.setattr(vm._fusion, "DATA", tmp_path)     # never write into the real pen history
    out = vm.predict(BROWSER_WEBM, "video", "Pen webm test")
    assert out["status"] in ("completed",)                # no crash on a header-less browser file
    assert "sampled frames" in out["summary"] or "No pigs" in out["summary"]
    if out["metrics"].get("fps_source"):
        assert out["metrics"]["fps_source"] == vm.TIMESTAMP_SOURCE and out["metrics"]["sample_interval_s"] == 0.5


def test_predict_passes_the_chosen_rate_to_the_video_analysis(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(vm, "_analyze_video", lambda path, pen, fps=None: seen.update(fps=fps) or {"status": "completed"})
    vm.predict(tmp_path / "x.mp4", "video", "Pen 1", options={"source_fps": 6.04})
    assert seen["fps"] == 6.04
    vm.predict(tmp_path / "x.mp4", "video", "Pen 1")
    assert seen["fps"] is None
