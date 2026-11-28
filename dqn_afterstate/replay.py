import numpy as np


class Replay:
    """Bufor doswiadczen: (cechy wybranego kandydata, r, done, kandydaci stanu nastepnego)."""

    def __init__(self, cap, n_actions, d_vec, height, width, use_grid):
        self.cap, self.A, self.H, self.W, self.use_grid = cap, n_actions, height, width, use_grid
        self.vec = np.zeros((cap, d_vec), np.float32)
        self.r = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, bool)
        self.nvec = np.zeros((cap, n_actions, d_vec), np.float16)
        self.nmask = np.zeros((cap, n_actions), bool)
        if use_grid:
            self.grid = np.zeros((cap, height, width), np.uint8)
            self.ngrid = np.zeros((cap, n_actions, (height * width + 7) // 8), np.uint8)
        self.i = 0
        self.size = 0

    def add(self, vec, grid, r, done, nvec, ngrid, nmask):
        i = self.i
        self.vec[i], self.r[i], self.done[i] = vec, r, done
        self.nvec[i], self.nmask[i] = (0 if done else nvec), (False if done else nmask)
        if self.use_grid:
            self.grid[i] = grid
            self.ngrid[i] = 0 if done else np.packbits(
                ngrid.reshape(self.A, -1).astype(np.uint8), axis=1)
        self.i = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n, rng):
        idx = rng.integers(0, self.size, n)
        out = dict(vec=self.vec[idx], r=self.r[idx], done=self.done[idx],
                   nvec=self.nvec[idx].astype(np.float32), nmask=self.nmask[idx])
        if self.use_grid:
            out["grid"] = self.grid[idx].astype(np.float32)
            bits = np.unpackbits(self.ngrid[idx], axis=2)[:, :, : self.H * self.W]
            out["ngrid"] = bits.reshape(n, self.A, self.H, self.W).astype(np.float32)
        return out
