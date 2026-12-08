from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from view_agent.envs._common.manipulator import ViewManipulator as ViewManipulatorBase
from view_agent.envs._common.geometry import (
    extrinsic_c2w_to_w2c,
    extrinsic_w2c_to_c2w,
    c2w_extrinsic_to_se3,
    w2c_extrinsic_to_se3,
    check_4x4,
    assert_rotation,
)


class ViewManipulator(ViewManipulatorBase):
    """
    Camera pose controller that keeps the canonical state as camera-to-world (c2w).
    Movement is Habitat-style body movement: forward/backward and strafing stay
    horizontal, up/down follow world-up, and yaw is about world-up.  Pitch therefore
    changes only where the camera looks, never where a subsequent horizontal move
    goes.  ``camera_local_movement=True`` selects the legacy camera-local mode, in
    which every move is along the camera's own axes.

    Movement (legacy camera-local mode in brackets):
      - Forward/backward: along the yaw-only horizontal heading [camera +Z].
      - Right/left:       horizontal, perpendicular to that heading [camera +X].
      - Up/down:          along world-up [camera screen-up ±Y, sign by image_y_down].

    Rotation:
      - Yaw: about WORLD up [camera-local Y].
      - Pitch: rotate around LOCAL camera right X (post-multiply in c2w).

    Discrete mode:
      If is_discrete=True, rotation is snapped so c2w intrinsic 'xyz' Euler
      angles are integer multiples of step_rotation_deg.

    Poses:
      - get_pose(mode='c2w'|'w2c'): returns extrinsic in requested convention.
      - get_world_se3 / set_world_se3: 6-DoF for c2w (camera absolute pose in world).
      - get_se3 / set_se3:             6-DoF for w2c (rarely needed; t is not camera center).
    """

    def __init__(
        self,
        step_translation: float = 0.5,
        step_rotation_deg: float = 30.0,
        world_up_axis: str = "Z",
        is_discrete: bool = False,
        is_snap_every_step: bool = True,
        image_y_down: bool = True,
        *,
        camera_local_movement: bool = False,
        pitch_limit_deg: Optional[float] = None,
    ):
        """
        Args:
            step_translation: translation step length in world units.
            step_rotation_deg: rotation step size in degrees.
            world_up_axis: 'Z' (ScanNet-style) or 'Y'.
            is_discrete: use fixed step sizes for actions.
            is_snap_every_step: if True, snap rotations to nearest multiples of
                step_rotation_deg after every rotation (Euler quantization).
                Only effective when is_discrete=True.
            image_y_down: if True, screen-up = camera (0,-1,0); else (0,+1,0).
            camera_local_movement: the legacy camera-local mode: translate and yaw
                along the camera's own axes instead of the yaw-only horizontal body
                basis and the configured world-up axis.
            pitch_limit_deg: if set, look up / look down stop at +/- this camera
                pitch (elevation of the viewing axis above the horizontal plane), the
                clamp the data generators apply. None (default): no clamp.
        """
        self.step_t = float(step_translation)
        self.step_r_deg = float(step_rotation_deg)
        self.step_r = np.radians(self.step_r_deg)
        self.up_axis = world_up_axis.upper()
        assert self.up_axis in ("Z", "Y"), "world_up_axis must be 'Z' or 'Y'"
        self.is_discrete = bool(is_discrete)
        self.is_snap_every_step = bool(is_snap_every_step) and self.is_discrete
        self.image_y_down = bool(image_y_down)
        self.camera_local_movement = bool(camera_local_movement)
        self.pitch_limit: Optional[float] = None if pitch_limit_deg is None else float(pitch_limit_deg)

        # Canonical pose: camera-to-world
        self.c2w = np.eye(4, dtype=np.float64)

    def configure_steps(self, step_translation=None, step_rotation_deg=None, pitch_limit_deg=None) -> None:
        """Runtime step change; keeps the cached radian step in sync with the degree one.

        ``pitch_limit_deg`` only moves an existing clamp: a manipulator built without one
        stays unclamped (a row's metadata does not switch the clamp on by itself).
        """
        if step_translation is not None:
            self.step_t = float(step_translation)
        if step_rotation_deg is not None:
            self.step_r_deg = float(step_rotation_deg)
            self.step_r = np.radians(self.step_r_deg)
        if pitch_limit_deg is not None and self.pitch_limit is not None:
            self.pitch_limit = float(pitch_limit_deg)

    # -------------------------------------------------------------------------
    # Initialization / getters / setters
    # -------------------------------------------------------------------------
    def reset(self, initial_extrinsic_c2w: np.ndarray | None = None) -> np.ndarray:
        """
        Reset to identity or provided camera-to-world (4x4). In discrete mode,
        the rotation is snapped to multiples of step_rotation_deg.
        """
        if initial_extrinsic_c2w is None:
            self.c2w = np.eye(4, dtype=np.float64)
        else:
            check_4x4(initial_extrinsic_c2w)
            self.c2w = initial_extrinsic_c2w.astype(np.float64)
        if self.is_snap_every_step:
            self._snap_rotation_in_place()
        return self.get_pose(mode="c2w")

    def get_pose(self, mode: str = "c2w") -> np.ndarray:
        """
        Return current extrinsic:
          - mode='c2w': camera-to-world (4x4)
          - mode='w2c': world-to-camera (4x4)
        """
        if mode == "c2w":
            return self.c2w.copy()
        elif mode == "w2c":
            return extrinsic_c2w_to_w2c(self.c2w)
        else:
            raise ValueError("mode must be 'c2w' or 'w2c'")

    # -------------------------------------------------------------------------
    # Discrete action API
    # -------------------------------------------------------------------------
    # step(): add 't'/'g' for on-screen CCW/CW (content rotation)
    def step(self, action: str, magnitude: Optional[float] = None) -> np.ndarray:
        a = action.strip().lower()
        # The continuous action space passes a per-action magnitude (meters for a
        # translation letter, degrees for a rotation one); None keeps the fixed step.
        # yaw_camera / pitch_camera / roll_camera take radians, which is why step_r is
        # stored in radians -- a magnitude arrives in degrees and has to be converted.
        t = self.step_t if magnitude is None else float(magnitude)
        r = self.step_r if magnitude is None else float(np.radians(magnitude))
        if   a == "w": self.move_forward(+t)
        elif a == "s": self.move_forward(-t)
        elif a == "a": self.move_right(-t)
        elif a == "d": self.move_right(+t)
        elif a == "y": self.move_screen_up(+t)
        elif a == "h": self.move_screen_up(-t)
        elif a == "q": self.yaw_camera(-r)  # turn left (local +Y)
        elif a == "e": self.yaw_camera(+r)  # turn right
        elif a == "r":
            ang = (+r) if self.image_y_down else (-r)  # look up
            self.pitch_camera(ang)
        elif a == "f":
            ang = (-r) if self.image_y_down else (+r)  # look down
            self.pitch_camera(ang)
        elif a == "t":
            # on-screen CCW (rotate content CCW) => camera roll negative
            self.roll_camera(-r)
        elif a == "g":
            # on-screen CW (rotate content CW) => camera roll positive
            self.roll_camera(+r)
        else:
            raise ValueError(f"Unsupported action: {action}")
        return self.get_pose(mode="c2w")


    # -------------------------------------------------------------------------
    # Movements in WORLD via c2w
    # -------------------------------------------------------------------------
    def move_forward(self, distance: float):
        """Move along the horizontal heading (legacy camera-local mode: along camera +Z)."""
        R_c2w, C_world = self._Rc_t_from_c2w(self.c2w)
        if self.camera_local_movement:
            dir_world = R_c2w @ np.array([0.0, 0.0, 1.0])
        else:
            _, dir_world = self._horizontal_basis(R_c2w)
        self._translate_camera_center(C_world, R_c2w, dir_world * distance)

    def move_right(self, distance: float):
        """Strafe horizontally (legacy camera-local mode: along camera +X, screen-right)."""
        R_c2w, C_world = self._Rc_t_from_c2w(self.c2w)
        if self.camera_local_movement:
            dir_world = R_c2w @ np.array([1.0, 0.0, 0.0])
        else:
            dir_world, _ = self._horizontal_basis(R_c2w)
        self._translate_camera_center(C_world, R_c2w, dir_world * distance)

    def move_screen_up(self, distance: float):
        """
        Translate up by `distance`: along world-up.
        Legacy camera-local mode: along screen-up; if image_y_down=True (OpenCV-like),
        screen-up = camera (0,-1,0), otherwise camera (0,+1,0).
        """
        R_c2w, C_world = self._Rc_t_from_c2w(self.c2w)
        if self.camera_local_movement:
            cam_up = (np.array([0.0, -1.0, 0.0]) if self.image_y_down
                      else np.array([0.0, 1.0, 0.0]))
            dir_world = R_c2w @ cam_up
        else:
            dir_world = self._world_up_vector()
        self._translate_camera_center(C_world, R_c2w, dir_world * distance)

    # -------------------------------------------------------------------------
    # Rotations (about camera center) in c2w
    # -------------------------------------------------------------------------
    def yaw_camera(self, angle_rad: float):
        """
        Yaw about world-up (legacy camera-local mode: about camera-local +Y).
        """
        R_c2w, C_world = self._Rc_t_from_c2w(self.c2w)
        if self.camera_local_movement:
            R_local = R.from_euler("y", angle_rad, degrees=False).as_matrix()
            R_new = R_c2w @ R_local
        else:
            # ``step('q')`` supplies a negative local-Y angle for turn-left.
            # OpenCV cameras have image +Y down, so their physical up is -Y;
            # reverse that sign when expressing the turn about world-up.
            world_angle = -angle_rad if self.image_y_down else angle_rad
            R_world = R.from_rotvec(self._world_up_vector() * world_angle).as_matrix()
            R_new = R_world @ R_c2w
        if self.is_snap_every_step:
            R_new = self._snap_rotation_matrix_c2w(R_new)
        self.c2w = self._compose_c2w(R_new, C_world)

    def pitch_camera(self, angle_rad: float):
        """
        Pitch around the camera's local +X axis by angle_rad, about the camera center.
        Implemented in c2w as: R_c2w' = R_c2w @ R_x(angle).
        With a pitch limit the angle is first cut so the pitch stops at the limit.
        """
        R_c2w, C_world = self._Rc_t_from_c2w(self.c2w)
        angle_rad = self._clamped_pitch_angle(R_c2w, angle_rad)
        R_local = R.from_euler("x", angle_rad, degrees=False).as_matrix()
        R_new = R_c2w @ R_local
        if self.is_snap_every_step:
            R_new = self._snap_rotation_matrix_c2w(R_new)
        self.c2w = self._compose_c2w(R_new, C_world)

        # Roll around camera local +Z (view axis)
    def roll_camera(self, angle_rad: float):
        """
        Roll around the camera's local +Z axis by angle_rad, about the camera center.
        Implemented in c2w as: R_c2w' = R_c2w @ R_z(angle)

        Note on on-screen rotation:
        - Positive camera roll (angle_rad > 0) makes the *content* appear to rotate CW.
        - Negative camera roll makes the content appear to rotate CCW.
        """
        R_c2w, C_world = self._Rc_t_from_c2w(self.c2w)
        R_local = R.from_euler("z", angle_rad, degrees=False).as_matrix()
        R_new = R_c2w @ R_local
        if self.is_snap_every_step:
            R_new = self._snap_rotation_matrix_c2w(R_new)
        self.c2w = self._compose_c2w(R_new, C_world)


    # -------------------------------------------------------------------------
    # 6-DoF conversions
    # -------------------------------------------------------------------------
    # ---- c2w (camera->world) absolute pose, single API with degrees flag ----
    def get_se3(self, degrees: bool = True) -> np.ndarray:
        """
        Return the camera-to-world pose as SE(3) = [cx, cy, cz, rx, ry, rz].
        - Translation (cx,cy,cz) is camera center in world coordinates.
        - Rotation (rx,ry,rz) are intrinsic 'xyz' Euler angles of the c2w rotation.
        - If degrees=True, angles are in degrees; otherwise radians.
        """
        R_c2w = self.c2w[:3, :3]
        C_world = self.c2w[:3, 3]
        eul = R.from_matrix(R_c2w).as_euler('xyz', degrees=degrees)
        return np.concatenate([C_world.astype(np.float64), eul.astype(np.float64)])


    def set_se3(self, pose6: np.ndarray, degrees: bool = True):
        """
        Set the camera-to-world pose from SE(3) = [cx, cy, cz, rx, ry, rz].
        - Translation (cx,cy,cz) is camera center in world coordinates.
        - Rotation (rx,ry,rz) are intrinsic 'xyz' Euler angles of the c2w rotation.
        - If degrees=True, input angles are interpreted as degrees; otherwise radians.
        - Discrete mode (if enabled) snaps the resulting rotation to step_rotation_deg.
        """
        pose6 = np.asarray(pose6, dtype=np.float64).reshape(-1)
        if pose6.shape[0] != 6:
            raise ValueError(f"pose6 must have shape (6,), got {pose6.shape}")
        C_world = pose6[:3]
        angles = pose6[3:]
        R_c2w = R.from_euler('xyz', angles, degrees=degrees).as_matrix()
        # optional snapping
        if self.is_snap_every_step:
            e = R.from_matrix(R_c2w).as_euler('xyz', degrees=False)
            e = self.step_r * np.round(e / self.step_r)
            R_c2w = R.from_euler('xyz', e, degrees=False).as_matrix()
        # compose c2w
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R_c2w
        M[:3, 3] = C_world
        self.c2w = M


    # -------------------------------------------------------------------------
    # Internal helpers (c2w)
    # -------------------------------------------------------------------------
    def _world_up_vector(self) -> np.ndarray:
        if self.up_axis == "Z":
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def pitch_deg(self, R_c2w: Optional[np.ndarray] = None) -> float:
        """Camera pitch in degrees: elevation of the viewing axis (+Z) above the
        horizontal plane, positive looking up. For ScanNet's roll-free poses this is
        ``rx + 90`` of the c2w Euler XYZ angles."""
        R_c2w = self.c2w[:3, :3] if R_c2w is None else R_c2w
        forward = R_c2w @ np.array([0.0, 0.0, 1.0])
        return float(np.degrees(np.arcsin(np.clip(np.dot(forward, self._world_up_vector()), -1.0, 1.0))))

    def _clamped_pitch_angle(self, R_c2w: np.ndarray, angle_rad: float) -> float:
        """The part of a pitch rotation that keeps |pitch| <= pitch_limit.

        Pitch moves by exactly the requested angle about camera-local X when the camera
        has no roll (every pose of the default action space), which is the model used here; with roll
        the cut is approximate. A rotation that would carry the pitch past the limit stops
        at it; a camera already beyond the limit (a row generated without the clamp) may
        rotate back toward it but no further away.
        """
        if self.pitch_limit is None:
            return angle_rad
        sign = 1.0 if self.image_y_down else -1.0     # +angle looks up iff the image y axis points down
        limit = float(self.pitch_limit)
        p0 = self.pitch_deg(R_c2w)
        p1 = p0 + sign * float(np.degrees(angle_rad))
        if p1 > limit and p1 > p0:
            p1 = max(limit, p0)
        elif p1 < -limit and p1 < p0:
            p1 = min(-limit, p0)
        return float(np.radians((p1 - p0) * sign))

    def _horizontal_basis(self, R_c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return unit (right, forward) vectors in the horizontal plane.

        Camera forward is projected first, which removes pitch.  The right
        vector is reconstructed from world-up, which also removes roll.  At a
        straight-up/down singularity, projected camera-right provides a stable
        fallback heading.
        """
        up = self._world_up_vector()
        raw_forward = R_c2w @ np.array([0.0, 0.0, 1.0])
        forward = raw_forward - up * float(np.dot(raw_forward, up))
        norm_forward = float(np.linalg.norm(forward))
        if norm_forward > 1e-10:
            forward /= norm_forward
            right = (np.cross(forward, up) if self.image_y_down
                     else np.cross(up, forward))
            right /= np.linalg.norm(right)
            return right, forward

        raw_right = R_c2w @ np.array([1.0, 0.0, 0.0])
        right = raw_right - up * float(np.dot(raw_right, up))
        norm_right = float(np.linalg.norm(right))
        if norm_right <= 1e-10:
            raise ValueError("camera forward and right are both parallel to world-up")
        right /= norm_right
        forward = (np.cross(up, right) if self.image_y_down
                   else np.cross(right, up))
        forward /= np.linalg.norm(forward)
        return right, forward

    @staticmethod
    def _Rc_t_from_c2w(M: np.ndarray):
        """Extract (R_c2w, C_world) from a 4x4 c2w matrix."""
        check_4x4(M)
        R_c2w = M[:3, :3]
        t = M[:3, 3]
        assert_rotation(R_c2w)
        return R_c2w, t

    @staticmethod
    def _compose_c2w(R_c2w: np.ndarray, C_world: np.ndarray) -> np.ndarray:
        """Compose a 4x4 c2w from rotation and camera center."""
        assert_rotation(R_c2w)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R_c2w
        M[:3, 3] = C_world.astype(np.float64)
        return M

    def _translate_camera_center(self, C_world: np.ndarray, R_c2w: np.ndarray, delta_world: np.ndarray):
        """
        Move camera center by delta in world coordinates, preserving orientation.
        """
        C_new = C_world + delta_world
        self.c2w = self._compose_c2w(R_c2w, C_new)

    # ----- discrete snapping on c2w -----
    def _snap_angles(self, eul_xyz_rad: np.ndarray) -> np.ndarray:
        """Snap each Euler angle (rad) to nearest multiple of step_r."""
        return self.step_r * np.round(eul_xyz_rad / self.step_r)

    def _snap_rotation_matrix_c2w(self, R_c2w: np.ndarray) -> np.ndarray:
        """Snap a c2w rotation matrix via Euler 'xyz' rounding."""
        e = R.from_matrix(R_c2w).as_euler('xyz', degrees=False)
        e = self._snap_angles(e)
        return R.from_euler('xyz', e, degrees=False).as_matrix()

    def _snap_rotation_in_place(self):
        """
        Snap current rotation (on c2w) while preserving camera center.
        """
        R_c2w, C_world = self._Rc_t_from_c2w(self.c2w)
        R_snapped = self._snap_rotation_matrix_c2w(R_c2w)
        self.c2w = self._compose_c2w(R_snapped, C_world)
