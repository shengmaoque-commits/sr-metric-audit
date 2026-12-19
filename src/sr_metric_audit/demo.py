"""Two deterministic synthetic pairs, with and without strong boundary errors."""

import numpy as np


def demo_pairs():
    for name, (h, w), magnitude in [("small", (48, 64), 2), ("large", (96, 128), 8)]:
        y, x = np.indices((h, w))
        channels = [2 * x + y, x + 3 * y, x + 2 * y + 17]
        gt = 40 + np.stack(channels, axis=-1) % 168
        noise = ((x + y * 3) % 5 - 2) * magnitude
        sr = gt + noise[:, :, None] * [1, -1, 1]
        edge = (y < 4) | (y >= h - 4) | (x < 4) | (x >= w - 4)
        sr[edge] += [30, 16, 24]
        yield {"key": "./" + name}, sr.astype(np.uint8), gt.astype(np.uint8)
