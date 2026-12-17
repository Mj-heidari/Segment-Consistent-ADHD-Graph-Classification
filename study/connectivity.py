"""Subject-local shrinkage and training-reference tangent coordinates."""
import numpy as np
from sklearn.covariance import oas

UPPER = np.triu_indices(190, 1)


def shrink(x):
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)
    cov, _ = oas(z, assume_centered=True)
    sd = np.sqrt(np.maximum(cov.diagonal(), 1e-8))
    return cov / np.outer(sd, sd)


def dynamic(x, length, step, segments):
    if len(x) < 2 * (length + step * (segments - 1)):
        raise ValueError("Not enough windows in each half")
    halves = []
    for half in np.array_split(x, 2):
        levels = []
        for width in (length, min(48, len(half))):
            last = (len(half)-width)//step
            windows = []
            for start in np.linspace(0, last, segments, dtype=int)*step:
                chunk = half[start:start+width]
                if chunk.std(0).min() < 1e-8:
                    raise ValueError("Constant ROI in a selected window")
                z = np.arctanh(np.clip(shrink(chunk), -.999, .999))
                np.fill_diagonal(z, 0)
                windows.append(z)
            levels.append(windows)
        halves.append(np.mean(levels, axis=0))
    return np.asarray(halves, dtype=np.float32)


def coordinates(corr, train, indices):
    """Log map at a fold-specific SPD arithmetic mean, in whitened coordinates."""
    d, q = np.linalg.eigh(corr[train].mean(0))
    w = (q * np.maximum(d, 1e-7)**-.5) @ q.T
    result = np.empty((len(indices), len(UPPER[0])), np.float32)
    for k, idx in enumerate(indices):
        d, q = np.linalg.eigh(w @ corr[idx] @ w.T)
        result[k] = ((q * np.log(np.maximum(d, 1e-7))) @ q.T)[UPPER]
    return result
