"""MUVERA fixed-dimensional encoding (SimHash partitioning + count-sketch projection)."""
import numpy as np


class MuveraEncoder:
    def __init__(self, dim=128, reps=10, k_sim=6, out_dim=4096, seed=42):
        rng = np.random.default_rng(seed)
        self.dim, self.reps, self.k, self.P, self.out_dim = dim, reps, k_sim, 2 ** k_sim, out_dim
        self.G = rng.standard_normal((reps, k_sim, dim)).astype(np.float32)
        total = reps * self.P * dim
        self.h = rng.integers(0, out_dim, total)
        self.s = rng.choice([-1.0, 1.0], total).astype(np.float32)
        self._w = (1 << np.arange(k_sim)).astype(np.int64)

    def encode(self, vecs: np.ndarray, is_query: bool) -> np.ndarray:
        vecs = vecs.astype(np.float32)
        parts = []
        for r in range(self.reps):
            ids = ((vecs @ self.G[r].T) > 0).astype(np.int64) @ self._w
            fde = np.zeros((self.P, self.dim), np.float32)
            np.add.at(fde, ids, vecs)
            if not is_query:                                   # document side: mean + fill empty partitions
                counts = np.bincount(ids, minlength=self.P)
                nz = counts > 0
                fde[nz] /= counts[nz, None]
                for p in np.where(~nz)[0]:
                    ham = np.unpackbits((ids ^ p).astype(np.uint8)[:, None], axis=1).sum(1)
                    fde[p] = vecs[int(np.argmin(ham))]
            parts.append(fde.reshape(-1))
        full = np.concatenate(parts)
        return np.bincount(self.h, weights=self.s * full, minlength=self.out_dim).astype(np.float32)