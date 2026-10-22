"""B3 样条 Starlet；不降采样，各向同性近似，反射边界。"""

import numpy as np
from scipy.ndimage import convolve1d


def decompose(image, levels=3):
    """返回细节列表与末层平滑图；原图 = 平滑图 + 所有细节。"""
    current = np.asarray(image, dtype=np.float64)
    if current.ndim != 2 or not current.size or not np.isfinite(current).all():
        raise ValueError("图像必须是非空、有限的二维数组。")
    if not isinstance(levels, int) or not 1 <= levels <= 10:
        raise ValueError("levels 必须为 1～10 的整数。")
    details = []
    for level in range(levels):
        step = 2**level
        kernel = np.zeros(4 * step + 1)
        kernel[::step] = np.array([1, 4, 6, 4, 1]) / 16
        smooth = convolve1d(current, kernel, axis=0, mode="reflect")
        smooth = convolve1d(smooth, kernel, axis=1, mode="reflect")
        details.append(current - smooth)
        current = smooth
    return details, current
