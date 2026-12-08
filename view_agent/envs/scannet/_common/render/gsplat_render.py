"""Render a pretrained 3D Gaussian Splatting reconstruction of a ScanNet scene with gsplat.

The renderer the paper's Table 3 GS block uses: same task instances, sharper pixels. PLY
checkpoints come from SceneSplat-7K's ScanNet split (HF `GaussianWorld/scannet_mcmc_3dgs`,
`<scene>/ckpts/point_cloud_30000.ply`), trained with the gsplat MCMC strategy and stored in
the standard 3DGS format (xyz + SH deg 3 + scale + rotation + opacity).

Cameras are OpenCV (+X right, +Y down, +Z forward) in ScanNet's own world frame -- the same
convention as the dataset rows and the Habitat mesh renderer -- so poses pass straight
through with no frame change.

Intrinsics (``camera_model``):

- ``"pinhole"`` (default): the K as given, rescaled by ``width / (2 cx)`` when that is not 1
  (a K that describes another render size).
- ``"habitat"``: the camera ``HabitatRenderer`` draws for the same K, so a 3DGS view and a mesh
  view of one pose cover the same rays. Habitat-Sim takes one horizontal FOV, from fx at the
  requested width, and square pixels with the principal point at the image centre (the row's
  cx / cy are not used); a K with fx != fy (ScanNet's) is drawn at height round(H fx / fy) and
  resampled to H bilinearly. With ScanNet's 256-pixel K (fx 231.04, fy 308.66, cx 127.66,
  cy 129.57) that is 256 x 192 at f = fx, stretched to 256 x 256; ``"pinhole"`` would scale K
  by 1.0026 and keep cy at 129.9, about 2 px lower than the mesh view.

Needs `torch` and `gsplat`, which habitat-sim 0.3.3 cannot share an interpreter with, so this
lives in its own conda env (view_agent/envs/habitat_gs/scripts/install_env.sh builds one).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np


class GaussianSplatRenderer:
    """One scene's gaussians, cached on the GPU; interface matches ``HabitatRenderer``."""

    CAMERA_MODELS = ("pinhole", "habitat")

    def __init__(self, file_path: str, sh_degree: int = 3, rasterize_mode: str = "antialiased",
                 device: Optional[str] = None, camera_model: str = "pinhole",
                 background: Optional[tuple] = None, **_ignored) -> None:
        import torch
        from gsplat import rasterization  # noqa: F401  (import here so --help needs no CUDA)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"3DGS PLY not found: {file_path}")
        if camera_model not in self.CAMERA_MODELS:
            raise ValueError(f"camera_model must be one of {self.CAMERA_MODELS}, got {camera_model!r}")
        self._torch = torch
        self.file_path = file_path
        self.sh_degree = int(sh_degree)
        self.rasterize_mode = rasterize_mode
        self.camera_model = camera_model
        # RGB in [0, 1] behind the gaussians; None = black (the default). The mesh renderer's
        # empty space is white (255, 255, 255).
        self.background = None if background is None else tuple(float(c) for c in background)
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self._load_ply(file_path)

    # ── loading ──────────────────────────────────────────────────────────────
    def _load_ply(self, path: str) -> None:
        from plyfile import PlyData

        torch = self._torch
        v = PlyData.read(path)["vertex"].data
        n = len(v)
        xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
        dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)
        rest_names = sorted((x for x in v.dtype.names if x.startswith("f_rest_")),
                            key=lambda s: int(s.split("_")[-1]))
        # Degree from the file, capped by what the caller asked for: the Habitat-GS corpus
        # is SH degree 0 (f_dc only), SceneSplat's ScanNet checkpoints are degree 3.
        file_degree = int(round(((len(rest_names) // 3 + 1) ** 0.5))) - 1 if rest_names else 0
        self.sh_degree = min(self.sh_degree, max(file_degree, 0))
        n_rest = (self.sh_degree + 1) ** 2 - 1
        # The PLY stores features_rest as [N, 3, K_rest]; gsplat wants [N, K_sh, 3].
        if n_rest:
            rest = np.stack([v[x] for x in rest_names[: n_rest * 3]], axis=-1).astype(np.float32)
            rest = rest.reshape(n, 3, n_rest).transpose(0, 2, 1)
        else:
            rest = np.zeros((n, 0, 3), dtype=np.float32)
        quats = torch.from_numpy(np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]],
                                          axis=-1).astype(np.float32)).to(self.device)
        self.means = torch.from_numpy(xyz).to(self.device)
        self.scales = torch.from_numpy(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]],
                                                axis=-1).astype(np.float32)).to(self.device).exp()
        self.quats = quats / quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.opacities = torch.sigmoid(torch.from_numpy(v["opacity"].astype(np.float32)).to(self.device))
        self.sh_colors = torch.from_numpy(np.concatenate([dc[:, None, :], rest], axis=1)).to(self.device)
        self.num_gaussians = n

    # ── rendering ────────────────────────────────────────────────────────────
    @staticmethod
    def _K3(K) -> np.ndarray:
        K = np.asarray(K, dtype=np.float64)
        if K.shape == (4, 4):
            return K[:3, :3]
        if K.shape == (3, 3):
            return K
        raise ValueError(f"camera_intrinsics must be 3x3 or 4x4, got {K.shape}")

    def render_image_from_cam_param(self, camera_intrinsics, camera_extrinsics,
                                    width: int = 512, height: int = 512) -> np.ndarray:
        """``camera_extrinsics`` is a 4x4 OpenCV c2w matrix, as for the mesh renderer."""
        import torch
        from gsplat import rasterization

        c2w = np.asarray(camera_extrinsics, dtype=np.float64).reshape(4, 4)
        w2c = np.linalg.inv(c2w).astype(np.float32)
        K = self._K3(camera_intrinsics).astype(np.float32)
        render_h = int(height)
        if self.camera_model == "habitat":
            K, render_h = self.habitat_camera(K, int(width), int(height))
        else:
            # K describes the dataset's render size; scale it when asked for another.
            scale = float(width) / (2.0 * K[0, 2]) if K[0, 2] > 0 else 1.0
            if abs(scale - 1.0) > 1e-6:
                K = K * np.array([[scale, 1, scale], [1, scale, scale], [1, 1, 1]], dtype=np.float32)
        with torch.no_grad():
            renders, _alphas, _info = rasterization(
                self.means, self.quats, self.scales, self.opacities, colors=self.sh_colors,
                viewmats=torch.from_numpy(w2c)[None].to(self.device),
                Ks=torch.from_numpy(K)[None].to(self.device),
                width=int(width), height=render_h, sh_degree=self.sh_degree,
                packed=False, rasterize_mode=self.rasterize_mode,
                backgrounds=None if self.background is None else
                torch.tensor(self.background, dtype=torch.float32, device=self.device)[None])
            img = renders[0].clamp(0, 1).detach().cpu().numpy()
        img = (img * 255.0 + 0.5).astype(np.uint8)
        if render_h != int(height):
            # as HabitatRenderer: drawn at the fy-corrected height, resampled to the requested one
            from PIL import Image

            img = np.asarray(Image.fromarray(img).resize((int(width), int(height)), Image.BILINEAR))
        return img

    @staticmethod
    def habitat_camera(K: np.ndarray, width: int, height: int):
        """(K, render height) of the camera HabitatRenderer draws for ``K`` at ``width x height``.

        Mirrors ``habitat_render._geometry_from_K``: the horizontal FOV from fx at ``width``,
        square pixels, the render height ``round(height * fx / fy)``; Habitat-Sim's frustum is
        symmetric, so the principal point is the image centre (gsplat samples pixel centres at
        +0.5, so the centre is ``width / 2``, ``render_h / 2``).
        """
        fx, fy = float(K[0, 0]), float(K[1, 1])
        if fx <= 0:
            raise ValueError(f"habitat camera needs fx > 0, got {fx}")
        render_h = max(1, int(round(height * fx / fy))) if fy > 0 else int(height)
        Kh = np.array([[fx, 0.0, width / 2.0], [0.0, fx, render_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        return Kh, render_h

    # ── lifecycle ────────────────────────────────────────────────────────────
    def close(self) -> None:
        for attr in ("means", "scales", "quats", "opacities", "sh_colors"):
            if hasattr(self, attr):
                delattr(self, attr)
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    release = close


__all__ = ["GaussianSplatRenderer"]
