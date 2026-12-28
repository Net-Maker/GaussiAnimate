import numpy as np


def simplex(h, b):
    options = [np.zeros(2)]
    for start, dr in [
        ([0.0, 0.0], [1.0, 0.0]),
        ([0.0, 0.0], [0.0, 1.0]),
        ([0.0, 1.0], [1.0, -1.0]),
    ]:
        u, v = np.array(start), np.array(dr)
        options.append(
            u + v * np.clip(v @ (b - h @ u) / max(1.0e-16, v @ h @ v), 0.0, 1.0)
        )
    x = np.linalg.lstsq(h, b, rcond=1e-10)[0]
    if min(x) >= 0.0 and x.sum() <= 1.0:
        options.append(x)
    return min(options, key=lambda x: x @ (h @ x - 2.0 * b))


class CameraFit:
    def __init__(self):
        self.h = np.zeros((2, 2, 2))
        self.b = np.zeros((2, 2))

    def update(self, triple, gain, bias, gt, seg):
        if (
            gt.shape != (*seg.shape, 3)
            or gt.dtype != np.uint8
            or not np.isin(seg, [0, 1]).all()
        ):
            raise ValueError("Expected an 8-bit image and a binary mask")
        if len(triple) != 3 or any(t.shape != (1, 3, *seg.shape) for t in triple):
            raise ValueError("All rendered candidates must match the calibration photo")

        def rgb(v):
            return v.detach()[0].permute(1, 2, 0).cpu().numpy()

        x, y, z = triple
        d = [rgb(y - x) * gain, rgb(z - x) * gain]
        r = gt.astype("f") * (seg[:, :, None] / np.float32(255)) - (
            rgb(x) * gain + bias
        )
        for j, m in enumerate([1.0, seg[:, :, None]]):
            for i in range(2):
                self.b[j, i] += np.sum(m * d[i] * r, dtype="d")
                for p in range(2):
                    self.h[j, i, p] += np.sum(m * d[i] * d[p], dtype="d")

    def solve(self):
        def opt(z):
            return simplex(self.h[0] + z * self.h[1], self.b[0] + z * self.b[1])

        def err(x):
            return np.einsum("i,kij,j->k", x, self.h, x) - 2 * (self.b @ x)

        if not np.isfinite(self.h).all() or not np.isfinite(self.b).all():
            raise ValueError("Nonfinite calibration data")
        z = 0.6
        x = opt(z)
        if err(x)[1] > 1e-9:
            lo = z
            for _ in range(24):
                z *= 2.0
                x = opt(z)
                if err(x)[1] <= 0:
                    break
            if err(x)[1] > 0:
                x = np.zeros(2)
            else:
                for _ in range(25):
                    mid = (z + lo) * 0.5
                    y = opt(mid)
                    if err(y)[1] <= 0:
                        z = mid
                        x = y
                    else:
                        lo = mid
        if err(x)[1] > 1.0e-7 or not np.isfinite(x).all():
            raise ValueError("Failed to satisfy the foreground constraint")
        return x.tolist(), dict(
            h=self.h.tolist(),
            b=self.b.tolist(),
            lambda_fg=z,
            objective_change=err(x).tolist(),
        )
