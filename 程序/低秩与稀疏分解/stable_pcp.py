"""Stable PCP：核范数 + L1，Frobenius 噪声球约束；共识 ADMM。"""

import numpy as np


def soft(x, threshold):
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)


def decompose(image, epsilon, weight=None, max_iter=1500, tol=1e-5):
    """求 min ||L||_* + weight ||S||_1，满足 ||Y-L-S||_F <= epsilon。

    返回低秩项、稀疏项和收敛诊断。达到迭代上限不表示收敛。
    """
    y = np.asarray(image, dtype=np.float64)
    if y.ndim != 2 or not y.size or not np.isfinite(y).all():
        raise ValueError("图像必须是非空、有限的二维数组。")
    weight = 1 / np.sqrt(max(y.shape)) if weight is None else float(weight)
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon 必须有限且非负。")
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("weight 必须有限且为正。")
    if not isinstance(max_iter, int) or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("max_iter 必须为正整数，tol 必须有限且为正。")
    scale = float(np.max(np.abs(y)))
    if scale == 0 or np.linalg.norm(y) <= epsilon:
        return np.zeros_like(y), np.zeros_like(y), {
            "converged": True, "iterations": 0, "constraint_norm": float(np.linalg.norm(y)),
            "epsilon": float(epsilon), "primal": 0.0, "dual": 0.0,
        }
    y = y / scale
    radius = epsilon / scale
    z_l, z_s = y.copy(), np.zeros_like(y)
    u_l, u_s = np.zeros_like(y), np.zeros_like(y)
    rho = 5.0
    reference = max(float(np.linalg.norm(y)), 1.0)
    converged = False
    for iteration in range(1, max_iter + 1):
        u, s, vt = np.linalg.svd(z_l - u_l, full_matrices=False)
        low = (u * np.maximum(s - 1 / rho, 0)) @ vt
        sparse = soft(z_s - u_s, weight / rho)
        a, b = low + u_l, sparse + u_s
        error = a + b - y
        norm = float(np.linalg.norm(error))
        # 到约束集合的欧氏投影：两块均分超出噪声球的误差。
        correction = 0.5 * max(0.0, 1 - radius / max(norm, 1e-300)) * error
        next_l, next_s = a - correction, b - correction
        primal = float(np.hypot(np.linalg.norm(low - next_l), np.linalg.norm(sparse - next_s)))
        dual = float(rho * np.hypot(np.linalg.norm(next_l - z_l), np.linalg.norm(next_s - z_s)))
        u_l += low - next_l
        u_s += sparse - next_s
        z_l, z_s = next_l, next_s
        feasibility = max(0.0, float(np.linalg.norm(y - low - sparse)) - radius)
        if max(primal, dual, feasibility) <= tol * reference:
            converged = True
            break
        if iteration % 10 == 0:
            factor = 2.0 if primal > 10 * dual else (0.5 if dual > 10 * primal else 1.0)
            rho *= factor
            u_l /= factor
            u_s /= factor
    low, sparse = low * scale, sparse * scale
    return low, sparse, {
        "converged": converged, "iterations": iteration,
        "constraint_norm": float(np.linalg.norm(image - low - sparse)),
        "epsilon": float(epsilon), "primal": primal / reference, "dual": dual / reference,
    }
