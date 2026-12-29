"""Video tests. They write their own small video, so no video file has to be committed."""
import cv2
import pytest

import generate_samples as gen
from particle_analyzer import Config
from particle_analyzer.video import analyze_video, frame_stream

CIRCLES = [(100, 100, 18.0), (300, 200, 22.0), (480, 320, 15.0)]


@pytest.fixture
def video_path(tmp_path):
    path = str(tmp_path / "moving.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    for f in range(20):                                    # three particles drifting to the right
        frame = gen.render([(x + 3 * f, y, r) for x, y, r in CIRCLES], noise=2, seed=f)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def test_every_sampled_frame_finds_the_particles(video_path):
    results, table = analyze_video(video_path, Config(), n_frames=5)
    assert [len(r.table) for _, r in results] == [3] * 5
    assert len(table) == 15 and "frame" in table.columns


def test_frame_stream_reads_all_frames(video_path):
    assert sum(1 for _ in frame_stream(video_path)) == 20


def test_missing_video_raises():
    with pytest.raises(IOError):
        list(frame_stream("no_such_file.mp4"))