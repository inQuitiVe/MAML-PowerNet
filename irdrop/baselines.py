"""Predictions from a few known positions without adapting a network."""

import torch


def distances(a, b):
    return ((a[:, None].double() - b[None].double()) ** 2).sum(-1).sqrt()


def kriging(support, query, y, length: float, noise: float):
    """Ordinary kriging (a Gaussian process with an unknown constant mean) and an
    exponential covariance. `length` is in um, `noise` is relative to the variance."""
    support, query, y = support.cpu(), query.cpu(), y.cpu().double()
    n = len(support)
    matrix = torch.ones(n + 1, n + 1, dtype=torch.float64)
    matrix[:n, :n] = torch.exp(-distances(support, support) / length) + noise * torch.eye(n, dtype=torch.float64)
    matrix[n, n] = 0
    right = torch.ones(n + 1, len(query), dtype=torch.float64)
    right[:n] = torch.exp(-distances(support, query) / length)
    return torch.linalg.solve(matrix, right)[:n].T @ y


def features(x):
    """Simple numbers of a window: each map in the middle and averaged over larger squares."""
    maps = x[:, :3]
    means = [maps[:, :, 15 - r:16 + r, 15 - r:16 + r].mean((2, 3)) for r in (0, 2, 6, 15)]
    return torch.cat(means, 1).cpu().double()


def ridge(sx, sy, qx, strength: float):
    """Linear regression on the features, returned for the support and the query."""
    a, b, y = features(sx), features(qx), sy.cpu().double()
    mean, std, offset = a.mean(0), a.std(0) + 0.1, y.mean()
    a, b = (a - mean) / std, (b - mean) / std
    weight = torch.linalg.solve(a.T @ a + strength * torch.eye(a.shape[1], dtype=torch.float64), a.T @ (y - offset))
    return a @ weight + offset, b @ weight + offset
