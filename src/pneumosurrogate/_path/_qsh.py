"""Copied from the research code of the study without changing the code (comments and docstrings removed). Sources: ../REUSE_vendor.csv."""
import numpy as np

class XPCA:

    def __init__(self, Xtr, kmax):
        keep = np.isfinite(Xtr).any(axis=0)
        self.keep = keep
        A = Xtr[:, keep]
        self.mu = np.nanmean(A, axis=0)
        A = np.where(np.isfinite(A), A, self.mu)
        A = A - A.mean(axis=0)
        n = len(A)
        G = A @ A.T
        eig, left = np.linalg.eigh(G)
        k = min(kmax, n - 1)
        eig, left = eig[-k:][::-1], left[:, -k:][:, ::-1]
        self.eig = eig
        self.total = float(np.trace(G))
        self.V = (left.T @ A) / np.sqrt(eig[:, None])
        self.sd = np.sqrt(eig / (n - 1))
        self.tr = (left * np.sqrt(eig)) / self.sd

    def score(self, Xte):
        B = Xte[:, self.keep]
        B = np.where(np.isfinite(B), B, self.mu)
        return ((B - self.mu) @ self.V.T) / self.sd
