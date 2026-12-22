"""Optional ManimGX 3D demo export: python -m facetrak.viz.simulation_video.

Requires Python >=3.13 and the ``animation`` extra. No camera or servo is opened.
"""
from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path


def demo_angles(elapsed: float) -> tuple[float, float]:
    """Deterministic demo motion in FaceTrak's pan/tilt degree convention."""
    return math.sin(elapsed * 0.4) * 120, 90 + math.cos(elapsed * 0.6) * 45


def create_scene(duration: float = 12):
    """Build the optional scene without importing ManimGX during normal startup."""
    import manimgx as m

    class PanTiltDemo(m.ThreeDScene):
        def construct(self):
            self.set_camera_orientation(
                phi=65 * m.DEGREES, theta=-55 * m.DEGREES,
                frame_center=[0, 0, 1.5], zoom=0.85,
            )
            base = m.Cylinder(radius=0.9, height=0.12, color="#334155")
            pole = m.Cylinder(radius=0.09, height=1.8, color="#94a3b8")
            pole.shift(0.9 * m.OUT)
            body = m.Cube(side_length=1, color="#38bdf8", fill_opacity=0.65)
            body.stretch(0.6, 0).stretch(1.3, 1).stretch(0.5, 2)
            lens = m.Cylinder(
                radius=0.18, height=0.12, direction=m.UP, color="#34d399",
            ).shift(0.7 * m.UP)
            self._camera_template = m.VGroup(body, lens)
            self.camera_body = self._camera_template.copy()
            # A wireframe frustum makes the viewing direction visible.
            corners = [(-0.8, 2.8, -0.5), (0.8, 2.8, -0.5),
                       (0.8, 2.8, 0.5), (-0.8, 2.8, 0.5)]
            self._beam_template = m.VGroup(
                *[m.Line([0, 0.7, 0], p, color="#34d399") for p in corners],
                *[m.Line(corners[i], corners[(i + 1) % 4], color="#34d399")
                  for i in range(4)],
            )
            self.beam = self._beam_template.copy()
            self._sight_template = m.Line([0, 0.7, 0], [0, 2.8, 0])
            self.sight = self._sight_template.copy()
            title = m.Text("FaceTrak | Pan-Tilt Demo", font_size=30)
            title.to_edge(m.UP)
            caption = m.Text("Simulated motion | no camera required", font_size=18)
            caption.to_edge(m.DOWN)
            self.add_fixed_in_frame_mobjects(title, caption)
            self.add(base, pole, self.camera_body, self.beam)
            clock = m.ValueTracker(0)
            self.set_angles(*demo_angles(0))
            self.camera_body.add_updater(
                lambda _: self.set_angles(*demo_angles(clock.get_value())),
            )
            self.play(clock.animate.set_value(duration), run_time=duration,
                      rate_func=m.linear)

        def set_angles(self, pan: float, tilt: float):
            # Scene uses Z-up; Tkinter's simulation uses Y-up. Rotate about
            # X first, then Z, with the same servo neutral and pan sign.
            for target, template in (
                (self.camera_body, self._camera_template),
                (self.beam, self._beam_template),
                (self.sight, self._sight_template),
            ):
                pose = template.copy()
                pose.rotate((90 - tilt) * m.DEGREES, axis=m.RIGHT,
                            about_point=m.ORIGIN)
                pose.rotate(pan * m.DEGREES, axis=m.OUT, about_point=m.ORIGIN)
                pose.shift(1.8 * m.OUT)
                target.become(pose)

    return PanTiltDemo()


def render_video(output: Path | str, *, duration: float = 12,
                 fps: int = 30, width: int = 1280, height: int = 720) -> Path:
    """Render an MP4, preserving existing files and restoring renderer config."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    if any(not isinstance(n, int) or n <= 0 or n % 2 for n in (width, height)):
        raise ValueError("width and height must be positive even integers")
    output = Path(output).resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("output must have an .mp4 extension")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    import manimgx as m

    previous = (m.config.pixel_width, m.config.pixel_height,
                m.config.frame_rate, m.config.background_color)
    try:
        m.config.pixel_width, m.config.pixel_height = width, height
        m.config.frame_rate = fps
        m.config.background_color = m.ManimColor("#0f172a")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as work:
            temporary = Path(work) / "render.mp4"
            create_scene(duration).render(temporary, preset="fast")
            # Publish only a finished render; link fails if another export
            # created the destination in the meantime.
            os.link(temporary, output)
    finally:
        (m.config.pixel_width, m.config.pixel_height,
         m.config.frame_rate, m.config.background_color) = previous
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("renders/pan-tilt.mp4"))
    parser.add_argument("--duration", type=float, default=12)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    try:
        result = render_video(**vars(args))
    except ModuleNotFoundError as exc:
        if exc.name != "manimgx":
            raise
        parser.exit(1, "ManimGX requires Python >=3.13. Install with:\n"
                    "  uv pip install --python .venv/bin/python -e '.[animation]'\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
