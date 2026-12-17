"""CPU SCDP: default TF-IDF, geometric-median distances, stratified sampling.

Adapted from he-y/NLP-Dataset-Pruning at
 d24a1f61dabc738c7c9bf2b66d990a70d9e17202, src/feature_extraction.py
and src/coreset.py. The matrix stays sparse; only the center is dense.
"""

from numbers import Integral

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _settings(cfg):
    settings = dict(n_strata=100, eps=1e-5, max_iter=1000, upper_factor=1.0001)
    settings.update(cfg)
    for key in ("n_strata", "max_iter"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not np.isfinite(settings["eps"]) or settings["eps"] <= 0:
        raise ValueError("eps must be finite and positive")
    if not np.isfinite(settings["upper_factor"]) or settings["upper_factor"] <= 1:
        raise ValueError("upper_factor must be finite and greater than one")
    if settings.get("zero_policy", "pooled") not in ("pooled", "separate"):
        raise ValueError("Unknown zero_policy")
    if settings.get("zero_policy") == "separate" and settings["n_strata"] < 2:
        raise ValueError("Separate zero rows require at least two strata")
    return settings


def _distances(matrix, center, row_norms):
    center_norm = float(center @ center)
    squared = row_norms + center_norm - 2 * np.asarray(matrix @ center).ravel()
    # Norm subtraction loses precision near coincident points. Recompute only
    # those rows directly, with O(D) scratch space rather than a dense N x D array.
    near = squared <= 32 * np.finfo(np.float64).eps * (row_norms + center_norm)
    for row in np.flatnonzero(near):
        residual = -center.copy()
        start, stop = matrix.indptr[row:row + 2]
        residual[matrix.indices[start:stop]] += matrix.data[start:stop]
        squared[row] = residual @ residual
    return np.sqrt(np.maximum(squared, 0))


def scores(texts, cfg):
    """Return float64 Euclidean distances to the modified Weiszfeld median."""
    settings = _settings(cfg)
    texts = list(texts)
    if not texts or any(not isinstance(text, str) for text in texts):
        raise ValueError("texts must be a nonempty sequence of strings")
    matrix = TfidfVectorizer().fit_transform(texts).tocsr()
    center = np.asarray(matrix.mean(axis=0)).ravel()
    row_norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    converged = False
    shift = 0.0
    for iteration in range(1, settings["max_iter"] + 1):
        distances = _distances(matrix, center, row_norms)
        nonzero = distances != 0
        zeros = len(texts) - int(nonzero.sum())
        if zeros == len(texts):
            converged = True
            shift = 0.0
            break
        inverse = np.zeros(len(texts), dtype=np.float64)
        inverse[nonzero] = 1 / distances[nonzero]
        inverse_sum = inverse.sum()
        target = np.asarray(matrix.T @ (inverse / inverse_sum)).ravel()
        if zeros:
            residual_norm = np.linalg.norm((target - center) * inverse_sum)
            ratio = 0.0 if residual_norm == 0 else zeros / residual_norm
            target = max(0.0, 1 - ratio) * target + min(1.0, ratio) * center
        shift = float(np.linalg.norm(target - center))
        center = target
        if shift < settings["eps"]:
            converged = True
            break
    distances = _distances(matrix, center, row_norms)
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite geometric median distances")
    return distances, dict(n_rows=len(texts), n_features=int(matrix.shape[1]),
                           nnz=int(matrix.nnz), iterations=iteration,
                           zero_rows=np.flatnonzero(matrix.getnnz(axis=1) == 0).tolist(),
                           converged=converged, final_shift=shift,
                           eps=float(settings["eps"]), max_iter=int(settings["max_iter"]))


def sample(distances, budget, seed, cfg, *, zero_rows=None):
    """Allocate smallest-capacity bins first, then sample each in stratum order.

    Capacity ties use ascending stratum index, making the reference's unspecified
    argsort tie order explicit. A private CPU generator preserves global RNGs.
    """
    import torch

    settings = _settings(cfg)
    values = np.asarray(distances, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("distances must be a finite nonnegative vector")
    if (isinstance(budget, bool) or not isinstance(budget, Integral)
            or not 0 <= budget <= len(values)):
        raise ValueError("budget must be an integer between zero and population size")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    strata = int(settings["n_strata"])
    groups = [[] for _ in range(strata)]
    # Zero TF-IDF rows generally have a nonzero distance to the geometric median.
    eligible = np.ones(len(values), dtype=bool)
    offset = 0
    if settings.get("zero_policy") == "separate":
        if (not isinstance(zero_rows, list)
                or any(type(i) is not int or not 0 <= i < len(values) for i in zero_rows)
                or zero_rows != sorted(set(zero_rows))):
            raise ValueError("Expected sorted unique zero_rows from the sparse matrix")
        if zero_rows:
            groups[0] = zero_rows
            eligible[zero_rows] = False
            offset = 1

    low = high = None
    if eligible.any():
        low = float(values[eligible].min())
        high = float(values[eligible].max() * settings["upper_factor"])
        if not np.isfinite(high):
            raise ValueError("Upper stratum boundary overflow")
        step = (high - low) / (strata - offset)
        if step == 0:
            groups[offset] = np.flatnonzero(eligible).tolist()
        else:
            for i in range(strata - offset):
                start, end = low + i * step, low + (i + 1) * step
                mask = eligible & (values >= start) & (values < end)
                groups[offset + i] = np.flatnonzero(mask).tolist()
    counts = [len(group) for group in groups]
    if sum(counts) != len(values):
        raise ValueError("Stratum boundaries did not cover every distance")
    quotas = [0] * strata
    remaining = int(budget)
    order = sorted(range(strata), key=lambda i: (counts[i], i))
    for index, group in enumerate(order):
        quotas[group] = min(counts[group], remaining // (strata - index))
        remaining -= quotas[group]
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    selected = []
    for group, quota in zip(groups, quotas):
        permutation = torch.randperm(len(group), generator=generator, device="cpu").tolist()
        selected.extend(group[i] for i in permutation[:quota])
    return selected, dict(counts=counts, quotas=quotas, min_distance=low,
                         upper_bound=high, n_strata=strata)
