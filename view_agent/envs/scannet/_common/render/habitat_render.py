"""Habitat-Sim mesh renderer — drop-in replacement for MeshRenderer.

Why this exists: Open3D renders through Filament -> EGL, and EGL enumerates devices
independently of CUDA. `CUDA_VISIBLE_DEVICES` therefore does NOT move an Open3D
context, so every render worker lands on EGL device 0 and multi-GPU rendering is
impossible (only single-GPU 4090/5090 boxes ever worked). Habitat-Sim exposes an
explicit `gpu_device_id` (it does eglQueryDevicesEXT + eglGetPlatformDisplayEXT
internally), which is verified to isolate: requesting gpu_device_id=6 grows GPU 6's
memory and no other GPU's.

Interface matches BaseRenderer so it can be swapped in behind UnifiedRenderer:
    render_image_from_cam_param(camera_intrinsics, camera_extrinsics, width, height)
with OpenCV-style c2w extrinsics, same as MeshRenderer.

Requires the separate `habitat` conda env (habitat-sim 0.3.3 headless):
    conda create -y -n habitat python=3.9
    conda install -y -n habitat habitat-sim headless -c conda-forge -c aihabitat
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Optional, Sequence

import numpy as np

# OpenCV camera (+X right, +Y down, +Z forward)  ->  Habitat/OpenGL camera
# (+X right, +Y up, -Z forward). Flipping Y and Z converts between them.
_CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])

# NOTE: ScanNet worlds are Z-up (scene0329_00 bounds x 0..9.6, y 0..11, z 0..2.8 —
# z is the ~2.8m ceiling height) while Habitat is nominally Y-up, BUT Habitat loads
# the mesh without re-orienting it, so no world rotation must be applied here.
# Measured: with a Z-up->Y-up rotation every frame is black; without it, 33% coverage.


def _geometry_from_K(K: np.ndarray, width: int, height: int):
    """Map a full pinhole K onto what habitat can express.

    Habitat takes a single horizontal FOV and derives the vertical one from the
    framebuffer aspect, so it can only represent SQUARE pixels. ScanNet's intrinsics are
    not square (default_intrinsics() is fx 462.07 / fy 617.31, ratio 1.34), so using fx
    alone leaves every frame vertically stretched by that ratio and showing ~30% too much
    vertical content compared with MeshRenderer.

    The fix is to render at a height that makes the implied vertical FOV match fy, then
    resample to the requested height. Want tan(vfov/2) = H/(2*fy) while habitat gives
    tan(vfov/2) = H_render/(2*fx), so H_render = H * fx / fy.

    Returns (hfov_deg, render_height).
    """
    K = np.asarray(K, dtype=np.float64)
    if K.shape == (4, 4):
        K = K[:3, :3]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    if fx <= 0:
        return 90.0, int(height)
    hfov = float(np.degrees(2.0 * math.atan(0.5 * width / fx)))
    if fy <= 0:
        return hfov, int(height)
    return hfov, max(1, int(round(height * fx / fy)))


#: Distinct render geometries one Simulator keeps sensors for (each is one small render
#: target). Normal use needs two: perspective (fx != fy) and square top-down.
_MAX_SENSOR_GEOMETRIES = 8


def _geometry_key(width: int, height: int, hfov: float) -> tuple:
    # hfov rounded so float noise in a scaled K (0.5 * K) maps to the same sensor;
    # 1e-4 deg moves the image edge by ~1e-3 px at 256.
    return (int(width), int(height), round(float(hfov), 4))


_BAKED_COLOR_GAIN = (1.0, 1.07, 1.16)
_BAKED_PERSPECTIVE_EXPOSURE = 1.08
_TOP_DOWN_ALIGNMENT_THRESHOLD = 0.95


def _make_color_lut(
    output_transfer: str, color_gain: Sequence[float]
) -> Optional[np.ndarray]:
    """Build a cheap output transform for ScanNet's baked vertex colours.

    Habitat's lit material clips highlights before the RGB observation reaches
    Python, so post-hoc exposure reduction cannot recover them.  The stable path is
    unlit vertex colour followed by an sRGB-like display transform.  A 256-entry LUT
    keeps that transform negligible on the per-frame hot path.
    """
    transfer = output_transfer.strip().lower()
    gains = np.asarray(tuple(color_gain), dtype=np.float32)
    if gains.shape != (3,) or not np.isfinite(gains).all() or np.any(gains <= 0):
        raise ValueError("color_gain must contain three finite positive values")
    if transfer == "none" and np.allclose(gains, 1.0):
        return None
    values = np.arange(256, dtype=np.float32) / 255.0
    if transfer == "srgb":
        values = np.where(
            values <= 0.0031308,
            12.92 * values,
            1.055 * np.power(values, 1.0 / 2.4) - 0.055,
        )
    elif transfer != "none":
        raise ValueError(
            f"Unsupported output_transfer={output_transfer!r}; expected 'none' or 'srgb'"
        )
    return np.clip(values[:, None] * gains[None, :] * 255.0 + 0.5, 0.0, 255.0).astype(
        np.uint8
    )


def _apply_color_lut(rgb: np.ndarray, lut: Optional[np.ndarray]) -> np.ndarray:
    if lut is None:
        return rgb
    return np.stack([lut[rgb[..., channel], channel] for channel in range(3)], axis=-1)


def _is_top_down_camera(
    c2w: np.ndarray, threshold: float = _TOP_DOWN_ALIGNMENT_THRESHOLD
) -> bool:
    """Return whether an OpenCV camera looks almost straight down in ScanNet Z-up."""
    forward = np.asarray(c2w, dtype=np.float64).reshape(4, 4)[:3, 2]
    norm = float(np.linalg.norm(forward))
    return norm > 0.0 and float(-forward[2] / norm) >= threshold


class HabitatRenderer:
    """Renders a ScanNet mesh through Habitat-Sim on an explicitly chosen GPU."""

    def __init__(
        self,
        file_path: str,
        gpu_device_id: int = 0,
        width: int = 512,
        height: int = 512,
        hfov_deg: float = 90.0,
        lighting: bool = False,
        light_intensity: float = 2.5,
        output_transfer: Optional[str] = None,
        color_gain: Optional[Sequence[float]] = None,
        perspective_exposure: Optional[float] = None,
        background=(1.0, 1.0, 1.0, 1.0),
        with_depth: bool = False,
        camera_intrinsics=None,
    ):
        """``with_depth`` adds a depth sensor beside the colour one (the colour output is
        unchanged, verified bit-identical) and keeps the last depth map in
        ``self.last_depth``; depth 0 marks pixels that hit no geometry (void), which the
        data generator's void-fraction gate reads.

        ``camera_intrinsics``: when given, the first sensor is built for the geometry
        this K implies at ``width`` x ``height`` (hfov and the fy-corrected render
        height, see ``_geometry_from_K``) instead of ``hfov_deg`` x ``height``, so the
        first render with that K uses it directly. Any other geometry still works: it
        gets its own sensor on first use (see ``_sensor_suffix``)."""
        # The NVIDIA GL driver busy-waits a full CPU core while a frame is on the GPU
        # (17.5 ms CPU per 17.6 ms frame, measured). A render service has hundreds of
        # workers queued on a handful of GPUs, so that spinning saturated every core of
        # the box and starved the HTTP loop, PNG encoding and everyone else's jobs.
        # USLEEP sleeps instead: 2.8 ms CPU/frame for +0.6 ms wall. Must be set before
        # the driver initialises, i.e. before habitat's first EGL call; callers can still
        # override it (e.g. __GL_YIELD=NOTHING to spin).
        os.environ.setdefault("__GL_YIELD", "USLEEP")
        import habitat_sim  # imported lazily: only the `habitat` env has it

        self._hs = habitat_sim
        self.file_path = file_path
        self.gpu_device_id = int(gpu_device_id)
        if camera_intrinsics is not None:
            hfov_deg, height = _geometry_from_K(camera_intrinsics, int(width), int(height))
        self._w, self._h, self._hfov = int(width), int(height), float(hfov_deg)
        # geometry key (w, render_h, hfov) -> uuid suffix of the sensors built for it
        self._geometries: dict = {}
        self._bg = tuple(background)
        self._with_depth = bool(with_depth)
        self.last_depth: Optional[np.ndarray] = None
        self._lighting = bool(lighting)
        self._light_intensity = float(light_intensity)
        if output_transfer is None:
            output_transfer = "none" if self._lighting else "srgb"
        if color_gain is None:
            color_gain = (1.0, 1.0, 1.0) if self._lighting else _BAKED_COLOR_GAIN
        if perspective_exposure is None:
            perspective_exposure = (
                1.0 if self._lighting else _BAKED_PERSPECTIVE_EXPOSURE
            )
        if not math.isfinite(perspective_exposure) or perspective_exposure <= 0:
            raise ValueError("perspective_exposure must be finite and positive")
        color_gain = tuple(color_gain)
        self._color_lut = _make_color_lut(output_transfer, color_gain)
        self._perspective_color_lut = _make_color_lut(
            output_transfer,
            tuple(gain * perspective_exposure for gain in color_gain),
        )
        self._sim = None
        self._build()

    # ── lifecycle ────────────────────────────────────────────────────────────
    def _build(self) -> None:
        hs = self._hs
        cfg = hs.SimulatorConfiguration()
        cfg.scene_id = self.file_path
        cfg.gpu_device_id = self.gpu_device_id  # the whole point — real isolation
        cfg.enable_physics = False
        # ScanNet meshes carry vertex colours and ship no lighting rig. NO_LIGHT_KEY
        # gives flat vertex-colour shading — correct but dark/flat. With lighting=True we
        # register a rig of directional lights to approximate Open3D's defaultLit PBR
        # (sun light + indirect intensity 20000) so the two renderers look comparable.
        if self._lighting:
            # override_scene_light_defaults is REQUIRED: without it the ScanNet .ply is
            # loaded on a flat vertex-colour path that ignores lights entirely (proved:
            # identical output at light intensity 3/8/20). With it, the mesh is rendered
            # lit so the rig below actually does something.
            cfg.scene_light_setup = self._hs.gfx.DEFAULT_LIGHTING_KEY
            cfg.override_scene_light_defaults = True
        else:
            cfg.scene_light_setup = self._hs.gfx.NO_LIGHT_KEY

        specs = self._sensor_specs("", self._w, self._h, self._hfov)
        agent_cfg = hs.agent.AgentConfiguration(sensor_specifications=specs)
        self._sim = hs.Simulator(hs.Configuration(cfg, [agent_cfg]))
        self._geometries = {_geometry_key(self._w, self._h, self._hfov): ""}
        if self._lighting:
            self._apply_lights()

    def _sensor_specs(self, suffix: str, width: int, height: int, hfov: float) -> list:
        """Sensor specs for one render geometry: colour (uuid ``rgb<suffix>``) and, with
        ``with_depth``, depth (``depth<suffix>``)."""
        hs = self._hs
        spec = hs.CameraSensorSpec()
        spec.uuid = "rgb" + suffix
        spec.sensor_type = hs.SensorType.COLOR
        spec.resolution = [int(height), int(width)]
        spec.hfov = float(hfov)
        spec.position = [0.0, 0.0, 0.0]  # sensor at the agent origin
        # Match MeshRenderer, whose background defaults to WHITE (1,1,1,1).
        # Habitat clears to black by default, which alone made renders look ~5x
        # darker than Open3D in mean-pixel terms even where geometry matched.
        spec.clear_color = list(self._bg)
        specs = [spec]
        if self._with_depth:
            depth = hs.CameraSensorSpec()
            depth.uuid = "depth" + suffix
            depth.sensor_type = hs.SensorType.DEPTH
            depth.resolution = [int(height), int(width)]
            depth.hfov = float(hfov)
            depth.position = [0.0, 0.0, 0.0]
            specs.append(depth)
        return specs

    def _apply_lights(self) -> None:
        """Directional rig approximating Open3D's sun + indirect ambient.

        w=0 in the vector means a DIRECTIONAL light. One bright key from above plus
        weaker fills from the four sides so interiors are not lit from one face only
        (a single sun leaves most of a room black).
        """
        hs = self._hs
        I = self._light_intensity

        def L(vec, k):
            return hs.gfx.LightInfo(
                vector=vec,
                color=[k * I, k * I, k * I],
                model=hs.gfx.LightPositionModel.Global,
            )

        lights = [
            L([0.0, 0.0, -1.0, 0.0], 1.0),  # key, from above (scene is Z-up)
            L([1.0, 0.0, -0.3, 0.0], 0.4),
            L([-1.0, 0.0, -0.3, 0.0], 0.4),
            L([0.0, 1.0, -0.3, 0.0], 0.4),
            L([0.0, -1.0, -0.3, 0.0], 0.4),
            L([0.0, 0.0, 1.0, 0.0], 0.25),  # bounce from the floor
        ]
        self._sim.set_light_setup(lights, hs.gfx.DEFAULT_LIGHTING_KEY)

    def _sensor_suffix(self, width: int, height: int, hfov: float) -> str:
        """Sensors for a request geometry, created on first use; returns their suffix.

        Resolution and FOV are baked into a sensor, and there is no working in-place FOV
        change in habitat-sim 0.3.3 (spec.hfov + sensor.set_projection_params(spec) is
        silently accepted and changes nothing: a 90-degree renderer asked for 60 degrees
        returned max pixel diff 0). Rebuilding the Simulator per geometry change used to
        be the answer, but that reloads the whole mesh (~1-2 s, plus the GPU-heavy context
        and IBL setup): the ScanNet perspective K (fx != fy) renders at 256x192 and the
        square top-down K at 256x256, so every perspective/top-down alternation in an
        episode paid two scene reloads. Instead each geometry gets its own sensor on the
        same Simulator (``add_sensor`` builds a render target, ~ms, no reload) and a
        render draws only the sensor it needs. Output is bit-identical to a Simulator
        built for that geometry.
        """
        if self._sim is None:
            # a previous rebuild failed and left no simulator: try again
            self._rebuild(width, height, hfov)
            return ""
        key = _geometry_key(width, height, hfov)
        suffix = self._geometries.get(key)
        if suffix is not None:
            return suffix
        if len(self._geometries) >= _MAX_SENSOR_GEOMETRIES:
            # A caller cycling through many geometries: start over with only this one
            # rather than growing render targets without bound.
            self._rebuild(width, height, hfov)
            return ""
        suffix = f"_{len(self._geometries)}"
        with contextlib.suppress(Exception):
            self._sim.renderer.acquire_gl_context()
        try:
            for spec in self._sensor_specs(suffix, width, height, hfov):
                self._sim.add_sensor(spec)
        except Exception:
            # half-added sensors would leave the agent inconsistent: rebuild cleanly
            self._rebuild(width, height, hfov)
            return ""
        self._geometries[key] = suffix
        return suffix

    def _rebuild(self, width: int, height: int, hfov: float) -> None:
        prev = (self._w, self._h, self._hfov)
        self.close()
        self._w, self._h, self._hfov = int(width), int(height), float(hfov)
        try:
            self._build()
        except Exception:
            # Do not leave a half-dead renderer behind with dims that claim otherwise;
            # restore them and re-raise. _sim stays None, so the next render retries the
            # build (_sensor_suffix) instead of dying on `self._sim.get_agent(0)` for the
            # life of the service.
            self._w, self._h, self._hfov = prev
            raise

    def close(self) -> None:
        if self._sim is not None:
            try:
                # Same context caveat as rendering: tearing down a simulator that is
                # not the current one aborts the process (SIGABRT on "no current
                # context"). Make it current first.
                with contextlib.suppress(Exception):
                    self._sim.renderer.acquire_gl_context()
                self._sim.close()
            except Exception:
                pass
            finally:
                self._sim = None
                self._geometries = {}

    # ── rendering ────────────────────────────────────────────────────────────
    def render_image_from_cam_param(
        self,
        camera_intrinsics,
        camera_extrinsics,
        width: int = 512,
        height: int = 512,
    ) -> np.ndarray:
        """camera_extrinsics is a 4x4 OpenCV-style c2w matrix (same as MeshRenderer)."""
        import quaternion  # provided by habitat-sim

        c2w = np.asarray(camera_extrinsics, dtype=np.float64).reshape(4, 4)
        hfov, render_h = _geometry_from_K(camera_intrinsics, int(width), int(height))
        suffix = self._sensor_suffix(int(width), render_h, hfov)

        # OpenCV cam -> OpenGL cam only. Do NOT rotate the world: Habitat loads the
        # ScanNet mesh in its native (Z-up) frame without converting it, so poses are
        # already in the right frame. Verified: applying a Z-up->Y-up rotation renders
        # pure black, passing the pose straight through renders the scene.
        c2w_gl = c2w @ _CV_TO_GL
        R, t = c2w_gl[:3, :3], c2w_gl[:3, 3]

        # Habitat keeps ONE current GL context per process, and constructing a new
        # Simulator steals it from every existing one — so with N resident scenes only
        # the last-built one can draw ("GL::Context::current(): no current context").
        # acquire_gl_context() makes THIS simulator current again; it is a no-op when
        # it already is, so the single-scene path pays nothing.
        with contextlib.suppress(Exception):
            self._sim.renderer.acquire_gl_context()

        state = self._hs.AgentState()
        state.position = t.astype(np.float32)
        state.rotation = quaternion.from_rotation_matrix(R)
        # sensor sits at the agent origin; give it the same pose
        for s in state.sensor_states.values():
            s.position = state.position
            s.rotation = state.rotation
        self._sim.get_agent(0).set_state(state, infer_sensor_states=False)

        # Draw only this geometry's sensors (get_sensor_observations() would draw every
        # sensor on the agent, one full mesh pass each).
        sensors = self._sim._sensors
        rgb_sensor = sensors["rgb" + suffix]
        rgb_sensor.draw_observation()
        rgb = np.asarray(rgb_sensor.get_observation())
        if self._with_depth:
            depth_sensor = sensors["depth" + suffix]
            depth_sensor.draw_observation()
            self.last_depth = np.asarray(depth_sensor.get_observation()).copy()
        if rgb.ndim == 3 and rgb.shape[2] == 4:  # RGBA -> RGB
            rgb = rgb[:, :, :3]
        # Return an ndarray, NOT a PIL Image: BaseRenderer's contract is what
        # MeshRenderer does (`return np.asarray(pil)`), and the service calls
        # `.astype(np.uint8)` on the result. Returning a PIL Image raised AttributeError
        # inside the worker, which handle()'s catch-all turned into HTTP 200 with zero
        # images — every habitat render silently produced nothing while the stress
        # harness counted it as a success.
        rgb = rgb.astype(np.uint8)
        if rgb.shape[0] != int(height):
            # rendered at the fy-corrected height; resample to what the caller asked for
            from PIL import Image

            rgb = np.asarray(
                Image.fromarray(rgb).resize((int(width), int(height)), Image.BILINEAR)
            )
        color_lut = (
            self._color_lut
            if _is_top_down_camera(c2w)
            else self._perspective_color_lut
        )
        return _apply_color_lut(rgb, color_lut)
