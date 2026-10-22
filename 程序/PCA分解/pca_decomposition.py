"""用 SVD 展示 PCA 在灰度图像矩阵上的完整过程。"""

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


def compute_pca(image: np.ndarray) -> dict:
    """把每一行视为样本、每一列视为特征，并通过 SVD 计算 PCA。"""
    if image.ndim != 2:
        raise ValueError("输入必须是二维灰度图像。")
    if image.shape[0] < 2:
        raise ValueError("PCA 至少需要两行样本。")

    # 每列的均值构成一条平均行；中心化后，各列均值为 0。
    mean_row = image.mean(axis=0, keepdims=True)
    centered = image - mean_row

    # Xc = U S V^T；V 的列就是 PCA 主方向。
    u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    scores = centered @ vt.T

    # 协方差矩阵的特征值等于 sigma_i^2 / (n_samples - 1)。
    explained_variance = singular_values**2 / (image.shape[0] - 1)
    total_variance = float(explained_variance.sum())
    if total_variance == 0.0:
        explained_variance_ratio = np.zeros_like(explained_variance)
    else:
        explained_variance_ratio = explained_variance / total_variance

    return {
        "mean_row": mean_row,
        "centered": centered,
        "u": u,
        "singular_values": singular_values,
        "components": vt,
        "scores": scores,
        "explained_variance": explained_variance,
        "explained_variance_ratio": explained_variance_ratio,
    }


def pca_mode(scores: np.ndarray, components: np.ndarray, index: int) -> np.ndarray:
    """返回 P_i = (Xc @ v_i) @ v_i^T；index 从 0 开始。"""
    return np.outer(scores[:, index], components[index, :])


def reconstruct(pca: dict, k: int) -> np.ndarray:
    """使用前 K 个主成分，加回均值后重构图像。"""
    k = min(k, len(pca["singular_values"]))
    centered_approximation = pca["scores"][:, :k] @ pca["components"][:k, :]
    return centered_approximation + pca["mean_row"]


def select_components_by_variance(pca: dict, threshold: float) -> int:
    """选择累计解释方差首次达到 threshold 的主成分数。"""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("variance_threshold 必须位于 (0, 1]。")
    cumulative = np.cumsum(pca["explained_variance_ratio"])
    if cumulative.size == 0 or cumulative[-1] == 0.0:
        return 1
    return int(np.searchsorted(cumulative, threshold) + 1)


def derive_feature_outputs(
    image: np.ndarray,
    pca: dict,
    k: int,
    detail_gain: float = 1.5,
    gamma: float = 0.75,
) -> dict:
    """把均值加前 K 主成分解释为背景，并构造残差响应。"""
    if not 1 <= k <= len(pca["singular_values"]):
        raise ValueError("feature_k 超出 PCA 分解项范围。")
    if detail_gain < 0.0 or not 0.0 < gamma <= 1.0:
        raise ValueError("detail_gain 必须非负，gamma 必须位于 (0, 1]。")
    background = reconstruct(pca, k)
    detail = image - background
    feature_score = np.abs(detail)
    minimum, maximum = _display_range(image)
    scale = maximum - minimum
    normalized = np.clip((background - minimum) / scale, 0.0, 1.0)
    brightened = minimum + scale * normalized**gamma
    enhanced = np.clip(brightened + detail_gain * detail, minimum, maximum)
    retained_variance = float(pca["explained_variance_ratio"][:k].sum())
    return {
        "feature_k": k,
        "background": background,
        "detail": detail,
        "feature_score": feature_score,
        "enhanced": enhanced,
        "retained_variance": retained_variance,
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
    """保存适合演示文稿的 PCA 背景—残差四联图。"""
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor="#111827")
    panels = [
        (image, "Original", "gray", image_range),
        (feature["background"], f"Mean + {feature['feature_k']} PCs", "gray", image_range),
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
        f"PCA variation separation | retained variance {feature['retained_variance']:.1%}",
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
    parser = argparse.ArgumentParser(description="PCA 灰度图像分解")
    parser.add_argument("image", type=Path, help="输入图像路径")
    parser.add_argument("--modes", type=int, default=3, help="单独显示和保存的 PCA mode 数量")
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[1, 5, 10, 20, 50],
        help="用于比较的主成分数量",
    )
    parser.add_argument("--max-side", type=int, default=0, help="输入最长边；0 表示不缩放")
    parser.add_argument("--feature-k", type=int, default=None, help="背景主成分数；默认按解释方差选择")
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=0.99,
        help="自动选择背景主成分数的累计解释方差阈值",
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
    output_base_dir = args.output_dir or Path("输出") / "PCA分解" / {"test": "演示图", "clean": "无噪声", "ordinary_noise": "普通噪声", "complex_noise": "复杂噪声"}.get(args.image.stem, args.image.stem)
    output_dir = create_run_dir(output_base_dir)

    pca = compute_pca(image)
    rank_limit = len(pca["singular_values"])
    mode_count = min(args.modes, rank_limit)
    k_values = sorted({min(k, rank_limit) for k in args.k_values})
    image_range = _display_range(image)
    feature_k = args.feature_k or select_components_by_variance(
        pca, args.variance_threshold
    )
    if not 1 <= feature_k <= rank_limit:
        raise ValueError(f"feature_k 必须位于 1 到 {rank_limit} 之间。")
    feature = derive_feature_outputs(
        image,
        pca,
        feature_k,
        detail_gain=args.detail_gain,
        gamma=args.gamma,
    )

    np.save(output_dir / "original.npy", image)
    np.save(output_dir / "mean_row.npy", pca["mean_row"])
    np.save(output_dir / "singular_values.npy", pca["singular_values"])
    np.save(output_dir / "explained_variance.npy", pca["explained_variance"])
    np.save(output_dir / "explained_variance_ratio.npy", pca["explained_variance_ratio"])
    mean_image = np.broadcast_to(pca["mean_row"], image.shape)
    Image.fromarray(_preview(image, value_range=image_range)).save(output_dir / "original.png")
    Image.fromarray(_preview(mean_image, value_range=image_range)).save(output_dir / "mean_image.png")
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

    mode_panels = [(image, "Original", False), (mean_image, "Mean image", False)]
    for index in range(mode_count):
        mode = pca_mode(pca["scores"], pca["components"], index)
        np.save(output_dir / f"mode_{index + 1}.npy", mode)
        Image.fromarray(_preview(mode, signed=True)).save(
            output_dir / f"mode_{index + 1}.png"
        )
        mode_panels.append((mode, f"PCA mode {index + 1} (zero-centered)", True))

    figures = [
        _save_figure_grid(
            mode_panels,
            "Mean and individual PCA modes",
            output_dir / "modes_overview.png",
            image_range,
        )
    ]

    reconstruction_panels = [(image, "Original", False)]
    k_metrics = {}
    for k in k_values:
        approximation = reconstruct(pca, k)
        error = approximation - image
        rmse = float(np.sqrt(np.mean(error**2)))
        cumulative_ratio = float(pca["explained_variance_ratio"][:k].sum())
        k_metrics[str(k)] = {
            "rmse": rmse,
            "max_abs_error": float(np.max(np.abs(error))),
            "cumulative_explained_variance_ratio": cumulative_ratio,
        }
        np.save(output_dir / f"reconstruction_k{k}.npy", approximation)
        Image.fromarray(_preview(approximation, value_range=image_range)).save(
            output_dir / f"reconstruction_k{k}.png"
        )
        reconstruction_panels.append(
            (approximation, f"K={k}, variance={cumulative_ratio:.1%}", False)
        )

    figures.append(
        _save_figure_grid(
            reconstruction_panels,
            "PCA reconstructions",
            output_dir / "reconstructions_overview.png",
            image_range,
        )
    )

    # 全部 scores @ components 等价于所有 PCA mode 相加，再加回均值。
    full_reconstruction = reconstruct(pca, rank_limit)
    full_error = full_reconstruction - image
    np.save(output_dir / "full_reconstruction.npy", full_reconstruction)
    Image.fromarray(_preview(full_reconstruction, value_range=image_range)).save(
        output_dir / "full_reconstruction.png"
    )

    component_indices = np.arange(1, rank_limit + 1)
    cumulative_ratio = np.cumsum(pca["explained_variance_ratio"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].semilogy(
        component_indices,
        np.maximum(pca["explained_variance"], np.finfo(float).tiny),
    )
    axes[0].set_title("Explained variance")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Variance (log scale)")
    axes[0].grid(alpha=0.3)
    axes[1].plot(component_indices, cumulative_ratio)
    axes[1].set_title("Cumulative explained variance")
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative ratio")
    axes[1].set_ylim(0, 1.01)
    axes[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "explained_variance.png", dpi=150, bbox_inches="tight")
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
            "variance_threshold": args.variance_threshold,
            "detail_gain": args.detail_gain,
            "gamma": args.gamma,
        },
        "shape": list(image.shape),
        "sample_definition": "each image row is one sample",
        "feature_definition": "each image column is one feature",
        "rank_limit": rank_limit,
        "saved_modes": mode_count,
        "feature_k": feature_k,
        "feature_retained_variance": feature["retained_variance"],
        "k_reconstructions": k_metrics,
        "all_modes_plus_mean_rmse": full_rmse,
        "all_modes_plus_mean_max_abs_error": float(np.max(np.abs(full_error))),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"图像尺寸：{image.shape[1]} x {image.shape[0]}")
    print(f"样本数：{image.shape[0]}，特征数：{image.shape[1]}")
    print(f"全部 PCA mode + mean 重构 RMSE：{full_rmse:.3e}")
    print(f"结果目录：{output_dir.resolve()}")

    if args.no_show:
        for figure in figures:
            plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
