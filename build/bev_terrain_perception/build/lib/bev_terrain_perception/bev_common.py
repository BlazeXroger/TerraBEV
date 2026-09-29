#!/usr/bin/env python3

import json
import math
from pathlib import Path

import numpy as np
from sensor_msgs.msg import Image

try:
    import cv2
except ImportError:
    cv2 = None


def image_to_numpy(msg: Image) -> np.ndarray:
    """Convert a ROS 32FC1/32FC3 Image into an owned float32 numpy array."""
    if msg.encoding == '32FC1':
        channels = 1
    elif msg.encoding == '32FC3':
        channels = 3
    else:
        raise ValueError(f'Unsupported image encoding: {msg.encoding}')

    arr = np.frombuffer(msg.data, dtype=np.float32)
    if channels == 1:
        return arr.reshape(msg.height, msg.width).copy()
    return arr.reshape(msg.height, msg.width, channels).copy()


def numpy_to_image(array: np.ndarray, header, encoding='32FC1') -> Image:
    """Convert a float array into a ROS Image without per-frame normalization."""
    arr = np.ascontiguousarray(array, dtype=np.float32)

    msg = Image()
    msg.header = header
    msg.height = int(arr.shape[0])
    msg.width = int(arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = False

    channels = 1 if arr.ndim == 2 else int(arr.shape[2])
    msg.step = msg.width * channels * 4
    msg.data = arr.tobytes()
    return msg


class LatestMapSaver:
    """
    Save only final representations, never timestamped intermediate frames.

    `*_latest.npy` is overwritten periodically as a crash-safe checkpoint.
    `*_final.npy` is written on clean shutdown. PNGs are optional previews only.

    The saver intentionally keeps a reference to the newest output rather than
    copying the whole map on every callback. Nodes in this package create a new
    output array for each update and do not mutate it after handing it here.
    """

    def __init__(
        self,
        save_dir,
        name,
        metadata=None,
        save_latest=True,
        save_final=True,
        save_preview=False,
    ):
        self.save_dir = Path(save_dir).expanduser()
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.name = str(name)
        self.metadata = dict(metadata or {})
        self.save_latest_enabled = bool(save_latest)
        self.save_final_enabled = bool(save_final)
        self.save_preview = bool(save_preview)

        self.last_array = None
        self.last_metadata = dict(self.metadata)

    def update(self, array, header=None, extra_metadata=None, write_latest=False):
        self.last_array = array

        meta = dict(self.metadata)
        if header is not None:
            meta['frame_id'] = header.frame_id
            meta['stamp_sec'] = int(header.stamp.sec)
            meta['stamp_nanosec'] = int(header.stamp.nanosec)
        if extra_metadata:
            meta.update(extra_metadata)
        self.last_metadata = meta

        if write_latest and self.save_latest_enabled:
            self._write('latest')

    def save_final(self):
        if self.last_array is None or not self.save_final_enabled:
            return
        self._write('final')

    def _write(self, suffix):
        arr = np.asarray(self.last_array, dtype=np.float32)
        np.save(self.save_dir / f'{self.name}_{suffix}.npy', arr)

        with open(self.save_dir / f'{self.name}_metadata.json', 'w') as f:
            json.dump(self.last_metadata, f, indent=2)

        if self.save_preview and cv2 is not None:
            preview = self._make_preview(arr)
            if preview is not None:
                cv2.imwrite(str(self.save_dir / f'{self.name}_{suffix}.png'), preview)

    @staticmethod
    def _make_preview(arr):
        if arr.ndim == 3 and arr.shape[2] == 3:
            out = np.nan_to_num((arr + 1.0) * 127.5, nan=0.0)
            return np.clip(out, 0, 255).astype(np.uint8)

        valid = np.isfinite(arr)
        if not np.any(valid):
            return np.zeros(arr.shape[:2], dtype=np.uint8)

        values = arr[valid]
        lo = float(np.percentile(values, 2.0))
        hi = float(np.percentile(values, 98.0))

        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
            lo = float(np.min(values))
            hi = float(np.max(values))

        if hi <= lo:
            out = np.zeros(arr.shape, dtype=np.uint8)
            out[valid] = 127
            return out

        out = np.zeros(arr.shape, dtype=np.float32)
        out[valid] = (arr[valid] - lo) / (hi - lo)
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def finite_difference_derivatives(height, resolution):
    """
    Calculate z_x, z_y, z_xx, z_yy, z_xy once for a height map.

    Central differences are emitted only where all required neighboring height
    cells are valid. Unknown cells remain NaN.
    """
    h = np.asarray(height, dtype=np.float32)
    valid = np.isfinite(h)

    zx = np.full_like(h, np.nan)
    zy = np.full_like(h, np.nan)
    zxx = np.full_like(h, np.nan)
    zyy = np.full_like(h, np.nan)
    zxy = np.full_like(h, np.nan)

    # First/second derivative in x (image columns).
    mask_x = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    dx = (h[:, 2:] - h[:, :-2]) / (2.0 * resolution)
    dxx = (h[:, 2:] - 2.0 * h[:, 1:-1] + h[:, :-2]) / (resolution ** 2)
    zx_view = zx[:, 1:-1]
    zxx_view = zxx[:, 1:-1]
    zx_view[mask_x] = dx[mask_x]
    zxx_view[mask_x] = dxx[mask_x]

    # First/second derivative in y (image rows).
    mask_y = valid[2:, :] & valid[1:-1, :] & valid[:-2, :]
    dy = (h[2:, :] - h[:-2, :]) / (2.0 * resolution)
    dyy = (h[2:, :] - 2.0 * h[1:-1, :] + h[:-2, :]) / (resolution ** 2)
    zy_view = zy[1:-1, :]
    zyy_view = zyy[1:-1, :]
    zy_view[mask_y] = dy[mask_y]
    zyy_view[mask_y] = dyy[mask_y]

    # Mixed derivative.
    mask_xy = (
        valid[2:, 2:] & valid[2:, :-2]
        & valid[:-2, 2:] & valid[:-2, :-2]
        & valid[1:-1, 1:-1]
    )
    dxy = (
        h[2:, 2:] - h[2:, :-2] - h[:-2, 2:] + h[:-2, :-2]
    ) / (4.0 * resolution ** 2)
    zxy_view = zxy[1:-1, 1:-1]
    zxy_view[mask_xy] = dxy[mask_xy]

    return zx, zy, zxx, zyy, zxy


def metric_xy_grids(shape, resolution, x_min, y_min):
    """Create metric x/y grids aligned with BEV row/column indexing."""
    ny, nx = shape
    xs = x_min + (np.arange(nx, dtype=np.float64) + 0.5) * resolution
    ys = y_min + (np.arange(ny, dtype=np.float64) + 0.5) * resolution
    return np.meshgrid(xs, ys)


def robust_plane_residual(height, x_grid, y_grid, iterations=5, min_points=20):
    """
    Robustly fit z = a*x + b*y + c and return height minus the fitted plane.

    Strong negative residuals are rejected more aggressively so crater interiors
    do not pull the background terrain plane downward.
    """
    h = np.asarray(height, dtype=np.float64)
    valid = np.isfinite(h)

    if int(np.count_nonzero(valid)) < int(min_points):
        return (
            np.full_like(height, np.nan, dtype=np.float32),
            np.array([np.nan, np.nan, np.nan], dtype=np.float64),
            0.0,
        )

    x = x_grid[valid]
    y = y_grid[valid]
    z = h[valid]
    A = np.column_stack((x, y, np.ones_like(x)))

    keep = np.ones(z.shape[0], dtype=bool)
    coeff = np.array([0.0, 0.0, float(np.nanmedian(z))], dtype=np.float64)

    for _ in range(max(1, int(iterations))):
        if int(np.count_nonzero(keep)) < int(min_points):
            break

        coeff, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        residual = z - A @ coeff

        med = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - med)))
        sigma = max(1.4826 * mad, 1e-4)

        new_keep = (
            (residual > med - 1.5 * sigma)
            & (residual < med + 3.0 * sigma)
        )

        if np.array_equal(new_keep, keep):
            keep = new_keep
            break
        keep = new_keep

    plane = coeff[0] * x_grid + coeff[1] * y_grid + coeff[2]
    out = np.full_like(height, np.nan, dtype=np.float32)
    out[valid] = (h[valid] - plane[valid]).astype(np.float32)

    inlier_fraction = float(np.count_nonzero(keep)) / float(max(1, keep.size))
    return out, coeff, inlier_fraction
