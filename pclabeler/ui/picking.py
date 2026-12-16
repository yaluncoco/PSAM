"""Point picking in physical framebuffer pixels, not logical widget coordinates."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RenderFrame:
    view: np.ndarray
    projection: np.ndarray
    width: int
    height: int
    dpr: float

    def pixel(self, sx, sy):
        return int(np.floor(sx * self.dpr)), self.height - 1 - int(np.floor(sy * self.dpr))

    def project(self, xyz):
        # Preserve the two separate transforms used by the vertex shader.
        eye = xyz @ self.view[:, :3].T + self.view[:, 3]
        clip = eye @ self.projection.T
        front = clip[:, 3] > 1e-6
        ndc = clip[:, :3] / np.where(front, clip[:, 3], 1)[:, None]
        pixels = np.floor((ndc[:, :2] * 0.5 + 0.5) * (self.width, self.height)).astype(np.int64)
        visible = (
            front
            & (np.abs(ndc[:, 2]) <= 1)
            & (pixels >= 0).all(axis=1)
            & (pixels < (self.width, self.height)).all(axis=1)
        )
        return pixels, ndc[:, 2], visible

    def cpu_pick(self, xyz, ids, sx, sy, radius):
        """Compatibility path: nearest raster pixel, nearest depth, then draw order (GL_LESS)."""
        x, y = self.pixel(sx, sy)
        limit = (radius * self.dpr) ** 2
        best = (float("inf"), float("inf"), -1)
        mvp = self.projection @ self.view
        xplane = mvp[0] - ((2 * x + 1) / self.width - 1) * mvp[3]
        for start in range(0, len(xyz), 400_000):
            sub = xyz[start : start + 400_000]
            dx = np.einsum("ij,j->i", sub, xplane[:3]) + xplane[3]
            w = np.einsum("ij,j->i", sub, mvp[3, :3]) + mvp[3, 3]
            rows = np.flatnonzero(np.abs(dx) <= (radius * self.dpr + 1.5) * 2 / self.width * w)
            if not rows.size:
                continue
            pixels, depth, valid = self.project(sub[rows])
            dist = ((pixels - (x, y)) ** 2).sum(1)
            hits = np.flatnonzero(valid & (dist <= limit))
            if hits.size:
                k = hits[np.lexsort((depth[hits], dist[hits]))[0]]
                best = min(best, (int(dist[k]), float(depth[k]), start + int(rows[k])))
        return None if best[2] < 0 else int(ids[best[2]])


def unpack_ids(rgba):
    """24-bit draw slot + 1. Clear color (zero) is not a point."""
    rgb = rgba[:, :, :3].astype(np.int32)
    return (rgb[:, :, 0] | (rgb[:, :, 1] << 8) | (rgb[:, :, 2] << 16)) - 1
