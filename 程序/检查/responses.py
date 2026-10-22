"""原图响应、多尺度 LoG 和统一峰值提取。坐标为 (row, column)。"""

import numpy as np
from scipy.ndimage import gaussian_laplace, maximum_filter, label


def noise_sigma(image):
    """2×2 对角高通的 MAD 估计；纹理、异方差噪声会影响此估计。"""
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("噪声估计需要至少 2×2 的有限二维数组。")
    hh = (x[1:, 1:] - x[:-1, 1:] - x[1:, :-1] + x[:-1, :-1]) / 2
    return float(np.median(np.abs(hh - np.median(hh))) / 0.6744897501960817)


def log_response(image, scales=(1.0, 2.0, 3.0)):
    """亮斑产生正响应；sigma² 用于尺度归一化。"""
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("图像必须是非空、有限的二维数组。")
    if not scales or any(not np.isfinite(s) or s <= 0 for s in scales):
        raise ValueError("尺度必须有限且为正。")
    return np.max([-s*s * gaussian_laplace(x, s, mode="reflect") for s in scales], axis=0)


def peaks(response, radius=3):
    """正局部峰值；合并平台，并按分值降序执行欧氏距离抑制。包含边界。"""
    x = np.asarray(response, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("响应必须是非空、有限的二维数组。")
    if not isinstance(radius, int) or radius < 1:
        raise ValueError("radius 必须为正整数。")
    mask = (x > 0) & (x == maximum_filter(x, size=2*radius+1, mode="constant", cval=-np.inf))
    labels, count = label(mask, structure=np.ones((3, 3)))
    candidates = []
    for index in range(1, count + 1):
        coords = np.argwhere(labels == index)
        r, c = coords[np.argmax(x[coords[:, 0], coords[:, 1]])]
        candidates.append((float(x[r, c]), int(r), int(c)))
    accepted = []
    for score, r, c in sorted(candidates, key=lambda p: (-p[0], p[1], p[2])):
        if all((r-a[1])**2 + (c-a[2])**2 > radius**2 for a in accepted):
            accepted.append((score, r, c))
    return accepted
