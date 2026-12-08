"""Top-down reference views for Habitat-GS, rendered with gsplat ("round 2" method).

A plain overhead render of a gaussian scene is useless: indoors the camera sees the ceiling, and
everywhere an overhead camera is far off the reconstruction's training views, so it gets smear.
The released corpus fixed this in its round-2 top-down pass
(``rerender_habitat_gs_top_down.py``, method ``height_clipped_native_gaussian_splat``); this is
the same recipe on gsplat:

1. keep gaussians below the median task-camera height + 0.25 m (cuts the ceiling), with opacity
   logit > -4 and max log-scale < 0.5 (drops floaters and giant blobs), within a tube around the
   task cameras when they span <= 40 m (radius max(4 m, 0.15 x span)), and above the 0.5th
   height percentile of what is left;
2. bake each kept gaussian's colour from the direction of its nearest task camera (view-dependent
   SH evaluated once, then frozen);
3. render from the paper-era top-down camera (centre of the navmesh bounds, 0.75 x the larger
   horizontal extent above it, looking straight down, image-up = world -Z) at 512 px with a 90 deg
   FOV on a white background;
4. crop to the foreground (pixels > 18 from white, small specks dropped), square, 12% margin, and
   resize to the output size with LANCZOS; K is adjusted for the crop and the resize.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def _sh_basis(d, degree: int):
    """3DGS real SH basis (same signs as the reference rasterizer and gsplat), torch tensor (N, K)."""
    import torch

    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    cols = [torch.full_like(x, SH_C0)]
    if degree >= 1:
        cols += [-SH_C1 * y, SH_C1 * z, -SH_C1 * x]
    if degree >= 2:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        cols += [SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (2 * zz - xx - yy), SH_C2[3] * xz, SH_C2[4] * (xx - yy)]
    if degree >= 3:
        xx, yy, zz = x * x, y * y, z * z
        cols += [SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * x * y * z, SH_C3[2] * y * (4 * zz - xx - yy),
                 SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy), SH_C3[4] * x * (4 * zz - xx - yy),
                 SH_C3[5] * z * (xx - yy), SH_C3[6] * x * (xx - 3 * yy)]
    return torch.stack(cols, dim=1)


def render_top_down(scene, top_c2w: np.ndarray, view_positions: np.ndarray, *, render_size: int = 512,
                    output_size: int = 256, fov_deg: float = 90.0, ceiling_margin: float = 0.25,
                    lower_percentile: float = 0.5, opacity_logit_min: float = -4.0, max_log_scale: float = 0.5
                    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """(image HxWx3 uint8 at output_size, K for that image, lineage dict). ``scene`` is a SplatScene."""
    import torch
    from gsplat import rasterization
    from PIL import Image
    from scipy import ndimage
    from view_agent.envs.habitat_gs._common.splat import K_for_fov

    r = scene._r
    dev = r.means.device
    xyz = r.means
    pos = np.asarray(view_positions, dtype=np.float64).reshape(-1, 3)
    eye_h = float(np.median(pos[:, 1])) if len(pos) else float(torch.quantile(xyz[:, 1].float(), 0.45))
    upper = eye_h + ceiling_margin
    opacity_min = 1.0 / (1.0 + np.exp(-opacity_logit_min))           # stored opacities are sigmoids
    mask = torch.isfinite(xyz).all(dim=1) & (xyz[:, 1] <= upper) & (r.opacities > opacity_min) \
        & (r.scales.max(dim=1).values < float(np.exp(max_log_scale)))
    tube = None
    if len(pos) >= 2:
        span = float(np.ptp(pos[:, (0, 2)], axis=0).max())
        if span <= 40.0:
            tube = max(4.0, 0.15 * span)
            P = torch.from_numpy(pos[:, (0, 2)]).to(dev, torch.float32)
            idx = torch.nonzero(mask).squeeze(1)
            dmin = torch.full((len(idx),), float("inf"), device=dev)
            for s in range(0, len(idx), 1_000_000):
                q = xyz[idx[s:s + 1_000_000]][:, (0, 2)]
                dmin[s:s + 1_000_000] = torch.cdist(q, P).min(dim=1).values
            keep = torch.zeros_like(mask)
            keep[idx[dmin <= tube]] = True
            mask = keep
    idx = torch.nonzero(mask).squeeze(1)
    if len(idx) == 0:
        raise ValueError(f"{scene.scene_id}: top-down filter removed every gaussian")
    lower = float(torch.quantile(xyz[idx, 1].float().cpu(), lower_percentile / 100.0))
    idx = idx[xyz[idx, 1] >= lower]

    # nearest-camera colour bake
    sh = r.sh_colors[idx]                                   # (n, K, 3)
    deg = int(r.sh_degree)
    if deg >= 1 and len(pos):
        P3 = torch.from_numpy(pos).to(dev, torch.float32)
        rgb = torch.empty((len(idx), 3), device=dev)
        for s in range(0, len(idx), 500_000):
            q = xyz[idx[s:s + 500_000]]
            near = torch.cdist(q, P3).argmin(dim=1)
            d = q - P3[near]
            d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-8)
            basis = _sh_basis(d, deg)                       # (b, K)
            rgb[s:s + 500_000] = torch.einsum("nk,nkc->nc", basis, sh[s:s + 500_000, : basis.shape[1]]) + 0.5
    else:
        rgb = sh[:, 0, :] * SH_C0 + 0.5
    rgb = rgb.clamp(0.0, 1.0)

    K = K_for_fov(render_size, render_size, fov_deg)
    w2c = np.linalg.inv(np.asarray(top_c2w, dtype=np.float64)).astype(np.float32)
    with torch.no_grad():
        img, alpha, _ = rasterization(xyz[idx], r.quats[idx], r.scales[idx], r.opacities[idx], colors=rgb,
                                      viewmats=torch.from_numpy(w2c)[None].to(dev),
                                      Ks=torch.from_numpy(K.astype(np.float32))[None].to(dev),
                                      width=render_size, height=render_size, sh_degree=None, packed=True,
                                      rasterize_mode=scene.rasterize_mode)
        # White background: colour + (1 - alpha) * white (what a background colour does in the blend).
        img = img + (1.0 - alpha)
    image = (img[0].clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    # crop to the foreground, square with a 12% margin, then resize
    dist_white = np.linalg.norm(image.astype(np.int16) - 255, axis=2)
    fg = dist_white > 18
    labels, count = ndimage.label(ndimage.binary_dilation(fg, iterations=2))
    if count:
        sizes = np.bincount(labels.ravel())
        largest = int(sizes[1:].max(initial=0))
        keep_lab = np.flatnonzero(sizes[1:] >= max(50, int(largest * 0.004))) + 1
        fg &= np.isin(labels, keep_lab)
    ys, xs = np.nonzero(fg)
    H = W = render_size
    if len(xs):
        x0, x1 = np.percentile(xs, (0.1, 99.9))
        y0, y1 = np.percentile(ys, (0.1, 99.9))
        side = min(max(x1 - x0 + 1, y1 - y0 + 1) * 1.12, float(min(W, H)))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left = int(round(np.clip(cx - side / 2, 0, W - side)))
        top = int(round(np.clip(cy - side / 2, 0, H - side)))
        side = int(round(side))
    else:
        left, top, side = 0, 0, min(W, H)
    out = Image.fromarray(image).crop((left, top, left + side, top + side)).resize(
        (output_size, output_size), Image.Resampling.LANCZOS)
    scale = output_size / float(side)
    K_out = K.copy()
    K_out[0, 0] *= scale
    K_out[1, 1] *= scale
    K_out[0, 2] = (K_out[0, 2] - left) * scale
    K_out[1, 2] = (K_out[1, 2] - top) * scale
    lineage = {"method": "height_clipped_gaussian_splat_gsplat", "eye_height": eye_h, "upper_cutoff": upper,
               "lower_cutoff": lower, "tube_radius": tube, "selected_gaussians": int(len(idx)),
               "source_gaussians": int(scene.num_gaussians), "baked_sh_degree": deg,
               "render_size": render_size, "crop_xywh": [left, top, side, side], "view_positions": int(len(pos))}
    return np.asarray(out), K_out, lineage


__all__ = ["render_top_down"]
