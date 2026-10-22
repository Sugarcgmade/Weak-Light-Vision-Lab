"""简洁的二维经验模态分解（BEMD）教学实现。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.interpolate import griddata
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import QhullError


def find_local_extrema(image: np.ndarray, neighborhood_size: int = 3) -> tuple:
    """在整幅二维图像中寻找区域极大值和极小值。"""
    if neighborhood_size < 3 or neighborhood_size % 2 == 0:
        raise ValueError("neighborhood_size 必须是大于等于 3 的奇数。")

    local_max = maximum_filter(image, size=neighborhood_size, mode="reflect")
    local_min = minimum_filter(image, size=neighborhood_size, mode="reflect")
    maxima = (image == local_max) & (image > local_min)
    minima = (image == local_min) & (image < local_max)

    # 边界由后续的锚点处理，这里只保留内部极值。
    maxima[[0, -1], :] = False
    maxima[:, [0, -1]] = False
    minima[[0, -1], :] = False
    minima[:, [0, -1]] = False
    return maxima, minima


def _boundary_points(image: np.ndarray, points_per_edge: int = 32) -> np.ndarray:
    """添加边界锚点，使二维包络覆盖完整图像区域。"""
    height, width = image.shape
    count_x = min(points_per_edge, width)
    count_y = min(points_per_edge, height)
    xs = np.unique(np.linspace(0, width - 1, count_x, dtype=int))
    ys = np.unique(np.linspace(0, height - 1, count_y, dtype=int))

    top = np.column_stack((np.zeros_like(xs), xs))
    bottom = np.column_stack((np.full_like(xs, height - 1), xs))
    left = np.column_stack((ys, np.zeros_like(ys)))
    right = np.column_stack((ys, np.full_like(ys, width - 1)))
    return np.unique(np.vstack((top, bottom, left, right)), axis=0)


def _limit_points(points: np.ndarray, max_points: int) -> np.ndarray:
    """极值过多时均匀抽样，限制二维三角剖分的计算量。"""
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
    return points[indices]


def interpolate_envelope(
    image: np.ndarray,
    extrema_mask: np.ndarray,
    grid: tuple,
    max_extrema: int = 4000,
) -> np.ndarray:
    """从二维极值点插值得到一张平滑包络面。"""
    extrema = _limit_points(np.argwhere(extrema_mask), max_extrema)
    anchors = _boundary_points(image)
    points = np.unique(np.vstack((extrema, anchors)), axis=0)
    values = image[points[:, 0], points[:, 1]]

    try:
        # cubic 在二维中使用 Clough-Tocher 曲面，比逐行插值更符合 BEMD 定义。
        envelope = griddata(points, values, grid, method="cubic")
    except QhullError:
        envelope = griddata(points, values, grid, method="linear")

    if np.isnan(envelope).any():
        nearest = griddata(points, values, grid, method="nearest")
        envelope = np.where(np.isnan(envelope), nearest, envelope)
    return envelope


def decompose_bemd(
    image: np.ndarray,
    max_imfs: int = 3,
    max_siftings: int = 8,
    stop_threshold: float = 0.05,
    neighborhood_size: int = 3,
    max_extrema: int = 4000,
) -> dict:
    """对二维灰度图像执行 BEMD，返回 BIMF 列表和最终 residual。"""
    if image.ndim != 2:
        raise ValueError("BEMD 输入必须是二维灰度图像。")
    if max_imfs < 1 or max_siftings < 1:
        raise ValueError("max_imfs 和 max_siftings 必须大于等于 1。")
    if not 0.0 < stop_threshold < 1.0:
        raise ValueError("stop_threshold 必须位于 0 和 1 之间。")

    image = np.asarray(image, dtype=np.float64)
    residual = image.copy()
    bimfs = []
    sifting_counts = []
    candidate_diagnostics = []
    grid_y, grid_x = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    grid = (grid_y, grid_x)
    epsilon = np.finfo(np.float64).eps

    for _ in range(max_imfs):
        residual_maxima, residual_minima = find_local_extrema(
            residual, neighborhood_size
        )
        if residual_maxima.sum() < 4 or residual_minima.sum() < 4:
            break

        candidate = residual.copy()
        completed_siftings = 0
        converged = False
        stop_reason = "max_siftings_reached"
        final_relative_change = None
        final_envelope_mean_relative_norm = None

        for _ in range(max_siftings):
            maxima, minima = find_local_extrema(candidate, neighborhood_size)
            if maxima.sum() < 4 or minima.sum() < 4:
                stop_reason = "insufficient_extrema"
                break

            upper = interpolate_envelope(candidate, maxima, grid, max_extrema)
            lower = interpolate_envelope(candidate, minima, grid, max_extrema)
            envelope_mean = 0.5 * (upper + lower)

            # 从当前分量中减去上下包络均值，完成一次二维筛分。
            next_candidate = candidate - envelope_mean
            relative_change = float(
                np.sum((next_candidate - candidate) ** 2)
                / (np.sum(candidate**2) + epsilon)
            )
            envelope_mean_relative_norm = float(
                np.linalg.norm(envelope_mean)
                / (np.linalg.norm(candidate) + epsilon)
            )
            candidate = next_candidate
            completed_siftings += 1
            final_relative_change = relative_change
            final_envelope_mean_relative_norm = envelope_mean_relative_norm

            if relative_change < stop_threshold:
                converged = True
                stop_reason = "relative_change_below_threshold"
                break

        if completed_siftings == 0:
            break

        bimfs.append(candidate)
        sifting_counts.append(completed_siftings)
        candidate_diagnostics.append(
            {
                "converged": converged,
                "stop_reason": stop_reason,
                "sifting_count": completed_siftings,
                "final_relative_change": final_relative_change,
                "final_envelope_mean_relative_norm": final_envelope_mean_relative_norm,
            }
        )
        residual = residual - candidate

    reconstruction = residual.copy()
    for bimf in bimfs:
        reconstruction += bimf
    error = reconstruction - image

    return {
        "bimfs": bimfs,
        "residual": residual,
        "reconstruction": reconstruction,
        "sifting_counts": sifting_counts,
        "candidate_diagnostics": candidate_diagnostics,
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs_error": float(np.max(np.abs(error))),
    }


def derive_bemd_features(
    image: np.ndarray,
    result: dict,
    feature_imfs: list[int] | tuple[int, ...] = (1, 2),
) -> dict:
    """从指定 BIMF 构造细节、逐像素合成幅值和互补背景。"""
    if not result["bimfs"]:
        raise ValueError("BEMD 未提取到 BIMF，无法构造特征响应。")
    selected = sorted(set(feature_imfs))
    if not selected or selected[0] < 1 or selected[-1] > len(result["bimfs"]):
        raise ValueError(
            f"feature_imfs 必须位于 1 到 {len(result['bimfs'])} 之间。"
        )

    components = [result["bimfs"][index - 1] for index in selected]
    detail = np.sum(components, axis=0)
    feature_score = np.sqrt(np.sum([component**2 for component in components], axis=0))
    # 未选中的 BIMF 仍属于互补背景；只有选中全部 BIMF 时它才等于 residual。
    background = image - detail

    enriched = dict(result)
    enriched.update(
        {
            "feature_imfs": selected,
            "background": background,
            "detail": detail,
            "feature_score": feature_score,
        }
    )
    return enriched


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


def save_bemd_results(
    image: np.ndarray,
    result: dict,
    output_dir: str | Path,
) -> plt.Figure:
    """保存 BIMF、residual、重构结果和汇总图。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_range = _display_range(image)

    np.save(output_dir / "original.npy", image)
    Image.fromarray(_normalize_preview(image, value_range=image_range)).save(
        output_dir / "original.png"
    )

    for index, bimf in enumerate(result["bimfs"], start=1):
        np.save(output_dir / f"bimf_{index}.npy", bimf)
        Image.fromarray(_normalize_preview(bimf, signed=True)).save(
            output_dir / f"bimf_{index}.png"
        )

    np.save(output_dir / "residual.npy", result["residual"])
    np.save(output_dir / "reconstruction.npy", result["reconstruction"])
    if "feature_score" in result:
        np.save(output_dir / "background.npy", result["background"])
        np.save(output_dir / "detail.npy", result["detail"])
        np.save(output_dir / "feature_score.npy", result["feature_score"])
    Image.fromarray(_normalize_preview(result["residual"], value_range=image_range)).save(
        output_dir / "residual.png"
    )
    Image.fromarray(
        _normalize_preview(result["reconstruction"], value_range=image_range)
    ).save(
        output_dir / "reconstruction.png"
    )
    if "feature_score" in result:
        Image.fromarray(
            _normalize_preview(result["background"], value_range=image_range)
        ).save(output_dir / "background.png")
        Image.fromarray(_normalize_preview(result["detail"], signed=True)).save(
            output_dir / "detail.png"
        )
        Image.fromarray(_normalize_preview(result["feature_score"])).save(
            output_dir / "feature_score.png"
        )

    panels = [(image, "Original", "image")]
    panels.extend(
        (
            bimf,
            f"BIMF candidate {index} ({'converged' if diagnostic['converged'] else 'truncated'})",
            "signed",
        )
        for index, (bimf, diagnostic) in enumerate(
            zip(result["bimfs"], result["candidate_diagnostics"]), start=1
        )
    )
    panels.extend(
        [
            (result["residual"], "Residual", "image"),
            (result["reconstruction"], "Reconstruction", "image"),
        ]
    )

    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, (array, title, scale) in zip(axes, panels):
        if scale == "signed":
            limit = max(float(np.percentile(np.abs(array), 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap="gray", vmin=-limit, vmax=limit)
        else:
            axis.imshow(array, cmap="gray", vmin=image_range[0], vmax=image_range[1])
        axis.set_title(title)
        axis.axis("off")
    for axis in axes[len(panels) :]:
        axis.axis("off")

    figure.suptitle(
        f"2D BEMD | RMSE={result['rmse']:.3e}, "
        f"max error={result['max_abs_error']:.3e}"
    )
    figure.tight_layout()
    figure.savefig(output_dir / "bemd_overview.png", dpi=150, bbox_inches="tight")
    if "feature_score" in result:
        _save_ppt_overview(image, result, output_dir, image_range)
    return figure


def _save_ppt_overview(
    image: np.ndarray,
    result: dict,
    output_dir: Path,
    image_range: tuple[float, float],
) -> None:
    """保存 BEMD 的选定模式、互补背景和幅值响应四联图。"""
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor="#111827")
    panels = [
        (image, "Original", "gray", image_range),
        (result["background"], "Unselected components + residual", "gray", image_range),
        (result["feature_score"], "Selected BIMF magnitude", "magma", None),
        (result["detail"], "Selected BIMF sum (signed)", "gray", "signed"),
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
        axis.set_title(title, color="white", fontsize=15, pad=8)
        axis.axis("off")
    selected = ", ".join(str(index) for index in result["feature_imfs"])
    figure.suptitle(
        f"BEMD decomposition | selected BIMF: {selected}",
        color="white",
        fontsize=22,
        fontweight="bold",
    )
    figure.subplots_adjust(left=0.03, right=0.97, bottom=0.04, top=0.88, wspace=0.12, hspace=0.21)
    figure.savefig(
        output_dir / "ppt_overview.png",
        dpi=160,
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)
