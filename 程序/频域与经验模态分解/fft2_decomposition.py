"""使用二维 FFT 将灰度图像分成低频、中频和高频。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def decompose_fft2(
    image: np.ndarray,
    low_ratio: float = 0.10,
    high_ratio: float = 0.30,
    filter_kind: str = "butterworth",
    filter_order: int = 4,
) -> dict:
    """按频率半径分解图像，并构造低频背景与中高频响应。"""
    if image.ndim != 2:
        raise ValueError("FFT 输入必须是二维灰度图像。")
    if not 0.0 < low_ratio < high_ratio < 1.0:
        raise ValueError("需要满足 0 < low_ratio < high_ratio < 1。")
    if filter_kind not in {"hard", "butterworth"}:
        raise ValueError("filter_kind 必须是 hard 或 butterworth。")
    if filter_order < 1:
        raise ValueError("filter_order 必须大于等于 1。")

    image = np.asarray(image, dtype=np.float64)
    height, width = image.shape

    # 将零频率移动到频谱中心，便于构造同心圆频带。
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    freq_y = np.fft.fftshift(np.fft.fftfreq(height))
    freq_x = np.fft.fftshift(np.fft.fftfreq(width))
    grid_x, grid_y = np.meshgrid(freq_x, freq_y)
    radius = np.hypot(grid_x, grid_y)

    low_cutoff = low_ratio * radius.max()
    high_cutoff = high_ratio * radius.max()
    if filter_kind == "hard":
        masks = {
            "low": (radius < low_cutoff).astype(np.float64),
            "mid": ((radius >= low_cutoff) & (radius < high_cutoff)).astype(
                np.float64
            ),
            "high": (radius >= high_cutoff).astype(np.float64),
        }
    else:
        # 两个 Butterworth 低通之差形成中频；三者逐点相加严格等于 1。
        low_pass = 1.0 / (1.0 + (radius / low_cutoff) ** (2 * filter_order))
        broad_low_pass = 1.0 / (
            1.0 + (radius / high_cutoff) ** (2 * filter_order)
        )
        masks = {
            "low": low_pass,
            "mid": broad_low_pass - low_pass,
            "high": 1.0 - broad_low_pass,
        }

    components = {}
    for name, mask in masks.items():
        band_spectrum = spectrum * mask
        # 三个软掩膜可重叠，但逐点之和为 1，因此逆变换结果之和应恢复原图。
        components[name] = np.fft.ifft2(np.fft.ifftshift(band_spectrum)).real

    reconstruction = components["low"] + components["mid"] + components["high"]
    error = reconstruction - image
    background = components["low"]
    detail = components["mid"] + components["high"]
    feature_score = np.abs(detail)

    return {
        "spectrum": spectrum,
        "masks": masks,
        "components": components,
        "reconstruction": reconstruction,
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs_error": float(np.max(np.abs(error))),
        "low_cutoff": float(low_cutoff),
        "high_cutoff": float(high_cutoff),
        "low_ratio": low_ratio,
        "high_ratio": high_ratio,
        "filter_kind": filter_kind,
        "filter_order": filter_order,
        "background": background,
        "detail": detail,
        "feature_score": feature_score,
    }


def _display_range(array: np.ndarray) -> tuple[float, float]:
    """给原图及重构提供同一非退化显示范围。"""
    minimum = float(np.min(array))
    maximum = float(np.max(array))
    if minimum >= 0.0:
        return 0.0, maximum if maximum > 0.0 else 1.0
    if maximum == minimum:
        delta = max(abs(maximum), 1.0)
        return minimum - delta, maximum + delta
    return minimum, maximum


def _normalize_preview(
    array: np.ndarray,
    signed: bool = False,
    value_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """将浮点数组转换成仅用于观察的 8 位图像。"""
    array = np.asarray(array, dtype=np.float64)
    if signed:
        display_abs = float(np.percentile(np.abs(array), 99.5))
        if display_abs == 0.0:
            return np.full(array.shape, 128, dtype=np.uint8)
        scaled = 127.5 + 127.5 * array / display_abs
    else:
        minimum, maximum = value_range or _display_range(array)
        scaled = 255.0 * (array - minimum) / (maximum - minimum)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def save_fft2_results(
    image: np.ndarray,
    result: dict,
    output_dir: str | Path,
) -> plt.Figure:
    """保存 FFT 数值分量、预览图和汇总图，并返回 Matplotlib Figure。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_range = _display_range(image)

    np.save(output_dir / "original.npy", image)
    np.save(output_dir / "low_frequency.npy", result["components"]["low"])
    np.save(output_dir / "mid_frequency.npy", result["components"]["mid"])
    np.save(output_dir / "high_frequency.npy", result["components"]["high"])
    np.save(output_dir / "reconstruction.npy", result["reconstruction"])
    np.save(output_dir / "background.npy", result["background"])
    np.save(output_dir / "detail.npy", result["detail"])
    np.save(output_dir / "feature_score.npy", result["feature_score"])

    Image.fromarray(_normalize_preview(image, value_range=image_range)).save(
        output_dir / "original.png"
    )
    log_spectrum = np.log1p(np.abs(result["spectrum"]))
    Image.fromarray(_normalize_preview(log_spectrum)).save(output_dir / "spectrum.png")
    Image.fromarray(_normalize_preview(result["components"]["low"], signed=True)).save(
        output_dir / "low_frequency.png"
    )
    Image.fromarray(_normalize_preview(result["components"]["mid"], signed=True)).save(
        output_dir / "mid_frequency.png"
    )
    Image.fromarray(_normalize_preview(result["components"]["high"], signed=True)).save(
        output_dir / "high_frequency.png"
    )
    Image.fromarray(
        _normalize_preview(result["reconstruction"], value_range=image_range)
    ).save(
        output_dir / "reconstruction.png"
    )
    Image.fromarray(
        _normalize_preview(result["background"], value_range=image_range)
    ).save(output_dir / "background.png")
    Image.fromarray(_normalize_preview(result["detail"], signed=True)).save(
        output_dir / "detail.png"
    )
    Image.fromarray(_normalize_preview(result["feature_score"])).save(
        output_dir / "feature_score.png"
    )

    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    panels = [
        (image, "Original", "image"),
        (log_spectrum, "2D spectrum (log)", "spectrum"),
        (result["components"]["low"], "Low frequency (zero-centered)", "signed"),
        (result["components"]["mid"], "Mid frequency (zero-centered)", "signed"),
        (result["components"]["high"], "High frequency (zero-centered)", "signed"),
        (result["reconstruction"], "Reconstruction", "image"),
    ]
    for axis, (array, title, scale) in zip(axes.flat, panels):
        if scale == "image":
            axis.imshow(array, cmap="gray", vmin=image_range[0], vmax=image_range[1])
        elif scale == "signed":
            limit = max(float(np.percentile(np.abs(array), 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap="gray", vmin=-limit, vmax=limit)
        else:
            axis.imshow(array, cmap="magma")
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(
        f"2D FFT decomposition | RMSE={result['rmse']:.3e}, "
        f"max error={result['max_abs_error']:.3e}"
    )
    figure.tight_layout()
    figure.savefig(output_dir / "fft2_overview.png", dpi=150, bbox_inches="tight")
    _save_ppt_overview(image, result, output_dir, image_range)
    return figure


def _save_ppt_overview(
    image: np.ndarray,
    result: dict,
    output_dir: Path,
    image_range: tuple[float, float],
) -> None:
    """保存 16:9 分解图，展示三个频带及其可加重构。"""
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#111827")
    panels = [
        (image, "Original", "gray", image_range),
        (result["background"], "Low-frequency background", "gray", image_range),
        (result["components"]["mid"], "Mid-frequency component", "gray", "signed"),
        (result["components"]["high"], "High-frequency component", "gray", "signed"),
        (result["feature_score"], "Detail response |mid + high|", "magma", None),
        (result["reconstruction"], "Low + mid + high", "gray", image_range),
    ]
    for axis, (array, title, cmap, limits) in zip(axes.flat, panels):
        if limits is None:
            upper = max(float(np.percentile(array, 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap=cmap, vmin=0.0, vmax=upper)
        elif limits == "signed":
            bound = max(float(np.percentile(np.abs(array), 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap=cmap, vmin=-bound, vmax=bound)
        else:
            axis.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1])
        axis.set_title(title, color="white", fontsize=14, pad=8)
        axis.axis("off")
    figure.suptitle(
        f"FFT decomposition | {result['filter_kind']} | low {result['low_ratio']:.2f}, high {result['high_ratio']:.2f}",
        color="white",
        fontsize=22,
        fontweight="bold",
    )
    figure.subplots_adjust(left=0.03, right=0.97, bottom=0.035, top=0.88, wspace=0.12, hspace=0.24)
    figure.savefig(
        output_dir / "ppt_overview.png",
        dpi=160,
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)
