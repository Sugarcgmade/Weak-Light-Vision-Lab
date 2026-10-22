"""用奇异值分解（SVD）观察灰度图像的低秩结构。"""

import argparse
import json
import secrets
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_grayscale(path: str | Path, max_side: int = 0) -> np.ndarray:
    """保留灰度位深读取图像；可选缩放不量化到 uint8。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到输入图像：{path}")

    with Image.open(path) as source:
        if source.mode == "P":
            source = source.convert("RGB")
        array = np.asarray(source).astype(np.float64)
    if array.ndim == 2:
        image = array
    elif array.ndim == 3 and array.shape[2] >= 3:
        image = 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
    elif array.ndim == 3 and array.shape[2] == 1:
        image = array[..., 0]
    else:
        raise ValueError(f"不支持的图像 shape：{array.shape}")
    if image.size == 0 or not np.isfinite(image).all():
        raise ValueError("输入图像必须非空且全部为有限值。")
    if max_side > 0 and max(image.shape) > max_side:
        scale = max_side / max(image.shape)
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        float_image = Image.fromarray(np.asarray(image, dtype=np.float32), mode="F")
        image = np.asarray(float_image.resize(size, Image.Resampling.LANCZOS), dtype=np.float64)
    return image


def create_run_dir(base_dir: Path) -> Path:
    """在输出基目录下创建不会与旧实验混合的运行目录。"""
    while True:
        name = datetime.now().strftime("运行_%Y%m%d_%H%M%S_%f_") + secrets.token_hex(2)
        run_dir = base_dir / name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue


def compute_svd(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算经济型 SVD：X = U @ diag(S) @ Vt。"""
    if image.ndim != 2:
        raise ValueError("输入必须是二维灰度图像。")
    return np.linalg.svd(image, full_matrices=False)


def svd_mode(
    u: np.ndarray, singular_values: np.ndarray, vt: np.ndarray, index: int
) -> np.ndarray:
    """返回第 index 个 mode；index 从 0 开始。"""
    return singular_values[index] * np.outer(u[:, index], vt[index, :])


def reconstruct(
    u: np.ndarray, singular_values: np.ndarray, vt: np.ndarray, k: int
) -> np.ndarray:
    """使用前 K 个 mode 重构图像。"""
    k = min(k, len(singular_values))
    return (u[:, :k] * singular_values[:k]) @ vt[:k, :]


def select_rank_by_energy(singular_values: np.ndarray, threshold: float) -> int:
    """选择累计平方奇异值能量首次达到 threshold 的秩。"""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("energy_threshold 必须位于 (0, 1]。")
    energy = singular_values**2
    total = float(energy.sum())
    if total == 0.0:
        return 1
    return int(np.searchsorted(np.cumsum(energy) / total, threshold) + 1)


def derive_feature_outputs(
    image: np.ndarray,
    u: np.ndarray,
    singular_values: np.ndarray,
    vt: np.ndarray,
    k: int,
    detail_gain: float = 1.5,
    gamma: float = 0.75,
) -> dict:
    """把 Rank-K 重构解释为背景，并构造残差响应与演示增强图。"""
    if not 1 <= k <= len(singular_values):
        raise ValueError("feature_k 超出 SVD 分解项范围。")
    if detail_gain < 0.0 or not 0.0 < gamma <= 1.0:
        raise ValueError("detail_gain 必须非负，gamma 必须位于 (0, 1]。")
    background = reconstruct(u, singular_values, vt, k)
    detail = image - background
    feature_score = np.abs(detail)
    minimum, maximum = _display_range(image)
    scale = maximum - minimum
    normalized = np.clip((background - minimum) / scale, 0.0, 1.0)
    brightened = minimum + scale * normalized**gamma
    enhanced = np.clip(brightened + detail_gain * detail, minimum, maximum)
    retained_energy = float(
        np.sum(singular_values[:k] ** 2) / max(np.sum(singular_values**2), np.finfo(float).eps)
    )
    return {
        "feature_k": k,
        "background": background,
        "detail": detail,
        "feature_score": feature_score,
        "enhanced": enhanced,
        "retained_energy": retained_energy,
        "detail_gain": detail_gain,
        "gamma": gamma,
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


def _preview(
    array: np.ndarray,
    signed: bool = False,
    value_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """生成 8 位预览；有正负值的 mode 使用零值居中的映射。"""
    array = np.asarray(array, dtype=np.float64)
    if signed:
        limit = float(np.max(np.abs(array)))
        if limit == 0.0:
            return np.full(array.shape, 128, dtype=np.uint8)
        scaled = 127.5 + 127.5 * array / limit
    else:
        minimum, maximum = value_range or _display_range(array)
        scaled = 255.0 * (array - minimum) / (maximum - minimum)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _save_figure_grid(
    panels: list, title: str, path: Path, image_range: tuple[float, float]
) -> plt.Figure:
    """把若干图像排成简单网格并保存。"""
    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, (array, panel_title, signed) in zip(axes, panels):
        if signed:
            limit = max(float(np.max(np.abs(array))), np.finfo(float).eps)
            axis.imshow(array, cmap="gray", vmin=-limit, vmax=limit)
        else:
            axis.imshow(array, cmap="gray", vmin=image_range[0], vmax=image_range[1])
        axis.set_title(panel_title)
        axis.axis("off")
    for axis in axes[len(panels) :]:
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    return figure


def _save_ppt_overview(
    image: np.ndarray,
    feature: dict,
    output_dir: Path,
    image_range: tuple[float, float],
) -> plt.Figure:
    """保存适合演示文稿的低秩背景—残差四联图。"""
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor="#111827")
    panels = [
        (image, "Original", "gray", image_range),
        (feature["background"], f"Rank-{feature['feature_k']} background", "gray", image_range),
        (feature["feature_score"], "Residual response |X - B|", "magma", None),
        (feature["enhanced"], "Illustrative enhancement", "gray", image_range),
    ]
    for axis, (array, title, cmap, limits) in zip(axes.flat, panels):
        if limits is None:
            upper = max(float(np.percentile(array, 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap=cmap, vmin=0.0, vmax=upper)
        else:
            axis.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1])
        axis.set_title(title, color="white", fontsize=18, pad=10)
        axis.axis("off")
    figure.suptitle(
        f"SVD low-rank separation | retained energy {feature['retained_energy']:.1%}",
        color="white",
        fontsize=24,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0.02, 0.02, 0.98, 0.94))
    figure.savefig(
        output_dir / "ppt_overview.png",
        dpi=160,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
    )
    return figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVD 灰度图像分解")
    parser.add_argument("image", type=Path, help="输入图像路径")
    parser.add_argument("--modes", type=int, default=3, help="单独显示和保存的 mode 数量")
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[1, 5, 10, 20, 50],
        help="用于比较的截断重构 K 值",
    )
    parser.add_argument("--max-side", type=int, default=0, help="输入最长边；0 表示不缩放")
    parser.add_argument("--feature-k", type=int, default=None, help="背景重构秩；默认按能量自动选择")
    parser.add_argument(
        "--energy-threshold",
        type=float,
        default=0.99,
        help="自动选择背景秩时的累计平方奇异值能量",
    )
    parser.add_argument("--detail-gain", type=float, default=1.5, help="演示增强细节增益")
    parser.add_argument("--gamma", type=float, default=0.75, help="演示增强背景 gamma")
    parser.add_argument("--output-dir", type=Path, default=None, help="自定义输出目录")
    parser.add_argument("--no-show", action="store_true", help="保存结果但不弹出窗口")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.modes < 1 or any(k < 1 for k in args.k_values):
        raise ValueError("modes 和所有 K 值必须大于等于 1。")
    if args.max_side != 0 and args.max_side < 16:
        raise ValueError("max_side 应为 0 或不小于 16。")

    image = load_grayscale(args.image, args.max_side)
    output_base_dir = args.output_dir or Path("输出") / "SVD分解" / {"test": "演示图", "clean": "无噪声", "ordinary_noise": "普通噪声", "complex_noise": "复杂噪声"}.get(args.image.stem, args.image.stem)
    output_dir = create_run_dir(output_base_dir)

    # NumPy 直接完成 X = U S V^T。
    u, singular_values, vt = compute_svd(image)
    rank_limit = len(singular_values)
    mode_count = min(args.modes, rank_limit)
    k_values = sorted({min(k, rank_limit) for k in args.k_values})
    image_range = _display_range(image)
    feature_k = args.feature_k or select_rank_by_energy(
        singular_values, args.energy_threshold
    )
    if not 1 <= feature_k <= rank_limit:
        raise ValueError(f"feature_k 必须位于 1 到 {rank_limit} 之间。")
    feature = derive_feature_outputs(
        image,
        u,
        singular_values,
        vt,
        feature_k,
        detail_gain=args.detail_gain,
        gamma=args.gamma,
    )

    np.save(output_dir / "original.npy", image)
    np.save(output_dir / "singular_values.npy", singular_values)
    Image.fromarray(_preview(image, value_range=image_range)).save(output_dir / "original.png")
    for name in ("background", "detail", "feature_score", "enhanced"):
        np.save(output_dir / f"{name}.npy", feature[name])
    Image.fromarray(_preview(feature["background"], value_range=image_range)).save(
        output_dir / "background.png"
    )
    Image.fromarray(_preview(feature["detail"], signed=True)).save(
        output_dir / "detail.png"
    )
    Image.fromarray(_preview(feature["feature_score"])).save(
        output_dir / "feature_score.png"
    )
    Image.fromarray(_preview(feature["enhanced"], value_range=image_range)).save(
        output_dir / "enhanced.png"
    )

    mode_panels = [(image, "Original", False)]
    for index in range(mode_count):
        mode = svd_mode(u, singular_values, vt, index)
        np.save(output_dir / f"mode_{index + 1}.npy", mode)
        Image.fromarray(_preview(mode, signed=True)).save(
            output_dir / f"mode_{index + 1}.png"
        )
        mode_panels.append((mode, f"SVD mode {index + 1} (zero-centered)", True))

    figures = [
        _save_figure_grid(
            mode_panels,
            "Individual SVD modes",
            output_dir / "modes_overview.png",
            image_range,
        )
    ]

    reconstruction_panels = [(image, "Original", False)]
    k_metrics = {}
    for k in k_values:
        approximation = reconstruct(u, singular_values, vt, k)
        error = approximation - image
        rmse = float(np.sqrt(np.mean(error**2)))
        k_metrics[str(k)] = {"rmse": rmse, "max_abs_error": float(np.max(np.abs(error)))}
        np.save(output_dir / f"reconstruction_k{k}.npy", approximation)
        Image.fromarray(_preview(approximation, value_range=image_range)).save(
            output_dir / f"reconstruction_k{k}.png"
        )
        reconstruction_panels.append((approximation, f"K={k}, RMSE={rmse:.3f}", False))

    figures.append(
        _save_figure_grid(
            reconstruction_panels,
            "Truncated SVD reconstructions",
            output_dir / "reconstructions_overview.png",
            image_range,
        )
    )

    # 这次矩阵乘法等价于把全部 sigma_i * u_i * v_i^T 相加。
    full_reconstruction = reconstruct(u, singular_values, vt, rank_limit)
    full_error = full_reconstruction - image
    np.save(output_dir / "full_reconstruction.npy", full_reconstruction)
    Image.fromarray(_preview(full_reconstruction, value_range=image_range)).save(
        output_dir / "full_reconstruction.png"
    )

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.semilogy(
        np.arange(1, rank_limit + 1),
        np.maximum(singular_values, np.finfo(float).tiny),
    )
    axis.set_xlabel("Mode index")
    axis.set_ylabel("Singular value (log scale)")
    axis.set_title("Singular value curve")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "singular_values.png", dpi=150, bbox_inches="tight")
    figures.append(figure)

    figures.append(_save_ppt_overview(image, feature, output_dir, image_range))

    full_rmse = float(np.sqrt(np.mean(full_error**2)))
    summary = {
        "source_path": str(args.image.resolve()),
        "run_directory": str(output_dir.resolve()),
        "input_dtype": "float64",
        "input_value_range": [float(image.min()), float(image.max())],
        "parameters": {
            "modes": args.modes,
            "k_values": args.k_values,
            "max_side": args.max_side,
            "feature_k": args.feature_k,
            "energy_threshold": args.energy_threshold,
            "detail_gain": args.detail_gain,
            "gamma": args.gamma,
        },
        "shape": list(image.shape),
        "rank_limit": rank_limit,
        "saved_modes": mode_count,
        "feature_k": feature_k,
        "feature_retained_energy": feature["retained_energy"],
        "k_reconstructions": k_metrics,
        "all_modes_reconstruction_rmse": full_rmse,
        "all_modes_max_abs_error": float(np.max(np.abs(full_error))),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"图像尺寸：{image.shape[1]} x {image.shape[0]}")
    print(f"奇异值数量：{rank_limit}")
    print(f"全部 mode 重构 RMSE：{full_rmse:.3e}")
    print(f"结果目录：{output_dir.resolve()}")

    if args.no_show:
        for figure in figures:
            plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
