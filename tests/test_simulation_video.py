"""Check angle conventions, invalid exports and an actual ManimGX scene."""
import math

import pytest

from facetrak.viz import simulation_video as video


def test_demo_angles_are_relative_to_start_time():
    assert video.demo_angles(0) == (0, 135)
    pan, tilt = video.demo_angles(math.pi / 0.8)
    assert pan == pytest.approx(120)
    assert tilt == pytest.approx(90 - 45 / math.sqrt(2))


@pytest.mark.parametrize("options", [
    {"duration": 0}, {"duration": float("nan")}, {"fps": 0},
    {"width": 321}, {"height": -2},
])
def test_invalid_export_does_not_create_a_file(tmp_path, options):
    output = tmp_path / "invalid.mp4"
    with pytest.raises(ValueError):
        video.render_video(output, **options)
    assert not output.exists()


def test_export_refuses_to_overwrite_existing_file(tmp_path):
    output = tmp_path / "existing.mp4"
    output.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        video.render_video(output)
    assert output.read_bytes() == b"keep me"


def test_scene_runs_with_real_manimgx_without_drawing():
    pytest.importorskip("manimgx")
    scene = video.create_scene(duration=0.2)
    film = scene.render()
    assert film is not None
    # Neutral servo tilt is 90 degrees: the optical axis points horizontally.
    scene.set_angles(0, 90)
    assert scene.sight.get_end() == pytest.approx([0, 2.8, 1.8])
    scene.set_angles(90, 90)
    assert scene.sight.get_end() == pytest.approx([-2.8, 0, 1.8])
    scene.set_angles(0, 0)
    assert scene.sight.get_end() == pytest.approx([0, 0, 4.6])
