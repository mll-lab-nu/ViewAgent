"""Habitat-GS scenes rendered with gsplat: the renderer of record for the 256 px corpus and service.

Why gsplat and not the habitat-gs fork. The fork rasterizes through CUDA-GL interop inside an EGL
context. On some hosts the interop is lost silently and every frame comes back black, and on
cards that also run heavy compute an EGL context can stall the GPU (Xid 109 CTX SWITCH
TIMEOUT). gsplat rasterizes the same ``.gs.ply`` in plain CUDA. Its ``antialiased`` mode is the
fork's mode: ``GaussianSplattingRenderer.cpp`` passes ``antialiasing = !avatarMode_``, i.e. on
for scenes, which is the 0.3 px low-pass with ``opacity * sqrt(det(cov) / det(cov + 0.3 I))``
in ``gaussian_cuda_rasterizer/forward.cu``, and that is gsplat's ``rasterize_mode="antialiased"``
too. ``classic`` is visibly sharper and differs by ~6-10 grey levels mean
absolute; do not mix the two in one corpus.

``packed=True`` is pixel-identical to ``packed=False`` (checked: max abs diff 0) and bounds the
memory of the 11.7M-gaussian scene45 to ~1 GB, so it is always on. Batched calls (several
cameras of one scene per rasterization) are pixel-identical to single calls too.

The navmesh comes from ``habitat_sim.PathFinder`` (CPU only, no Simulator / GL context), so one
interpreter (the ``habitat_gs_splat`` env: habitat-gs build + torch + gsplat) does both.

Cameras are OpenCV c2w in Habitat's Y-up world, as everywhere else in this corpus.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np

from view_agent.envs.habitat_gs._common.scene_list import default_root, scene_navmesh, scene_ply

#: The fork's mode; see the module docstring.
RASTERIZE_MODE = os.environ.get("HABITAT_GS_RASTERIZE_MODE", "antialiased")


def K_for_fov(width: int, height: int, hfov_deg: float = 90.0) -> np.ndarray:
    """Square-pixel pinhole K with principal point at the image centre (the corpus convention)."""
    f = 0.5 * float(width) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _K3(K) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    if K.shape == (4, 4):
        return K[:3, :3]
    if K.shape == (3, 3):
        return K
    raise ValueError(f"intrinsics must be 3x3 or 4x4, got {K.shape}")


class SplatScene:
    """One Habitat-GS scene: gaussians on a CUDA device, optional CPU navmesh."""

    def __init__(self, scene_id: str, root: Optional[str] = None, device: str = "cuda:0",
                 rasterize_mode: str = RASTERIZE_MODE, load_navmesh: bool = False):
        import torch
        from view_agent.envs.scannet._common.render.gsplat_render import GaussianSplatRenderer

        self.scene_id = scene_id
        self.root = root or default_root()
        self._torch = torch
        self.rasterize_mode = rasterize_mode
        self._r = GaussianSplatRenderer(scene_ply(self.root, scene_id), device=device,
                                        rasterize_mode=rasterize_mode)
        self.device = self._r.device
        self.num_gaussians = int(self._r.num_gaussians)
        self.sh_degree = int(self._r.sh_degree)
        self._pf = None
        if load_navmesh:
            _ = self.pathfinder

    # ------------------------------------------------------------------ navmesh (CPU)
    @property
    def pathfinder(self):
        if self._pf is None:
            import habitat_sim
            pf = habitat_sim.PathFinder()
            if not pf.load_nav_mesh(scene_navmesh(self.root, self.scene_id)):
                raise RuntimeError(f"{self.scene_id}: navmesh failed to load")
            self._pf = pf
        return self._pf

    def snap_to_navmesh(self, p) -> Optional[np.ndarray]:
        s = np.asarray(self.pathfinder.snap_point(np.asarray(p, dtype=np.float32)), dtype=np.float64)
        return s if np.all(np.isfinite(s)) else None

    def navmesh_bounds(self):
        lo, hi = self.pathfinder.get_bounds()
        return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)

    # ------------------------------------------------------------------ rendering
    def render_batch(self, Ks: Sequence, c2ws: Sequence, width: int, height: int) -> np.ndarray:
        """(B, H, W, 3) uint8 for B cameras of this scene (OpenCV c2w, K for this width/height)."""
        torch = self._torch
        from gsplat import rasterization

        Ks3 = []
        for K in Ks:
            K = _K3(K).copy()
            # Same rule as GaussianSplatRenderer / the service backend: a K written for another
            # render size (principal point not at width/2) is rescaled to this width.
            s = float(width) / (2.0 * K[0, 2]) if K[0, 2] > 0 else 1.0
            if abs(s - 1.0) > 1e-6:
                K[0, 0] *= s; K[0, 2] *= s; K[1, 1] *= s; K[1, 2] *= s
            Ks3.append(K)
        Ks3 = np.stack(Ks3).astype(np.float32)
        w2c = np.stack([np.linalg.inv(np.asarray(c, dtype=np.float64).reshape(4, 4)) for c in c2ws]).astype(np.float32)
        r = self._r
        with torch.no_grad():
            img, _alpha, _info = rasterization(
                r.means, r.quats, r.scales, r.opacities, colors=r.sh_colors,
                viewmats=torch.from_numpy(w2c).to(self.device), Ks=torch.from_numpy(Ks3).to(self.device),
                width=int(width), height=int(height), sh_degree=r.sh_degree,
                packed=True, rasterize_mode=self.rasterize_mode)
            out = (img.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
        return out

    def render(self, K, c2w, width: int, height: int) -> np.ndarray:
        return self.render_batch([K], [c2w], width, height)[0]

    # Interface of the other in-process renderers (HabitatGSRenderer / GaussianSplatRenderer).
    def render_image_from_cam_param(self, camera_intrinsics, camera_extrinsics, width: int = 256,
                                    height: int = 256) -> np.ndarray:
        return self.render(camera_intrinsics, camera_extrinsics, width, height)

    def gpu_bytes(self) -> int:
        """Bytes of the gaussian tensors (on whichever device they are)."""
        r = self._r
        return int(sum(t.numel() * t.element_size() for t in (r.means, r.quats, r.scales, r.opacities, r.sh_colors)))

    _TENSORS = ("means", "quats", "scales", "opacities", "sh_colors")

    def to(self, device: str) -> "SplatScene":
        """Move the gaussians to ``device``. ``"cpu"`` parks them in pinned host memory: the pinned
        copy is made once (exact, so renders after moving back are bit-identical) and kept, so later
        evictions only drop the GPU tensors and an upload is one host->device copy."""
        torch = self._torch
        dev = torch.device(device)
        r = self._r
        host = getattr(self, "_host_copy", None)
        if dev.type == "cpu":
            if host is None:
                host = {n: getattr(r, n).to("cpu").pin_memory() for n in self._TENSORS}
                self._host_copy = host
            for n in self._TENSORS:
                setattr(r, n, host[n])
        else:
            src = host if host is not None else {n: getattr(r, n) for n in self._TENSORS}
            for n in self._TENSORS:
                setattr(r, n, src[n].to(dev, non_blocking=True))
            torch.cuda.current_stream(dev).synchronize()
        r.device = dev
        self.device = dev
        return self

    def close(self) -> None:
        try:
            self._r.close()
        except Exception:
            pass


__all__ = ["K_for_fov", "RASTERIZE_MODE", "SplatScene"]
