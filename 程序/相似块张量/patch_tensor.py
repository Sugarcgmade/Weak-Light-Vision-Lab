"""从单帧灰度图像构造相似 patch 张量。"""

import argparse
import json
import secrets
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


def load_grayscale(path: str | Path) -> np.ndarray:
    """保留灰度位深读取图像，并用固定 RGB 权重转成 float64 灰度。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到输入图像：{path}")

    with Image.open(path) as source:
        if source.mode == "P":
            source = source.convert("RGB")
        image = np.asarray(source)
    image = image.astype(np.float64)
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] >= 3:
        rgb = image[..., :3]
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if image.ndim == 3 and image.shape[2] == 1:
        return image[..., 0]
    raise ValueError(f"不支持的图像 shape：{image.shape}")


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


def extract_center_patch(
    image: np.ndarray, center: tuple[int, int], size: int
) -> np.ndarray:
    """以 (row, column) 为中心截取奇数边长的 patch。"""
    if size < 1 or size % 2 == 0:
        raise ValueError("size 必须是正奇数，才能明确指定中心像素。")
    row, column = center
    half = size // 2
    if not (half <= row < image.shape[0] - half):
        raise ValueError("reference_center 的 row 太靠近上下边界。")
    if not (half <= column < image.shape[1] - half):
        raise ValueError("reference_center 的 column 太靠近左右边界。")
    return image[row - half : row + half + 1, column - half : column + half + 1]


def brightest_valid_center(image: np.ndarray, size: int) -> tuple[int, int]:
    """demo 未给坐标时，在能完整取 patch 的区域内选择最亮像素。"""
    if size < 1 or size % 2 == 0:
        raise ValueError("size 必须是正奇数。")
    if size > min(image.shape):
        raise ValueError("size 不能大于图像的最短边。")

    half = size // 2
    valid = image[half : image.shape[0] - half, half : image.shape[1] - half]
    local_row, local_column = np.unravel_index(np.argmax(valid), valid.shape)
    return int(local_row + half), int(local_column + half)


def highest_local_contrast_center(image: np.ndarray, size: int) -> tuple[int, int]:
    """选择相对局部均值偏离最明显、且局部方差不退化的合法中心。"""
    if size < 1 or size % 2 == 0 or size > min(image.shape):
        raise ValueError("size 必须是不大于图像最短边的正奇数。")
    array = np.asarray(image, dtype=np.float64)
    integral = np.pad(array.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    square_integral = np.pad(
        (array**2).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0))
    )

    def window_sum(table: np.ndarray) -> np.ndarray:
        return (
            table[size:, size:]
            - table[:-size, size:]
            - table[size:, :-size]
            + table[:-size, :-size]
        )

    count = size * size
    mean = window_sum(integral) / count
    variance = np.maximum(window_sum(square_integral) / count - mean**2, 0.0)
    half = size // 2
    centers = array[half : array.shape[0] - half, half : array.shape[1] - half]
    scale_floor = max(float(array.std()) * 0.05, np.finfo(float).eps)
    score = np.abs(centers - mean) / np.maximum(np.sqrt(variance), scale_floor)
    local_row, local_column = np.unravel_index(np.argmax(score), score.shape)
    return int(local_row + half), int(local_column + half)


def build_patch_tensor(
    image: np.ndarray,
    reference_center: tuple[int, int],
    size: int = 15,
    top_k: int = 8,
    stride: int = 4,
    exclusion_radius: float = 0.0,
    normalize_patches: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """选择与参考 patch 最相似的 K 个 patch，并沿第三维堆叠。"""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("输入必须是二维灰度图像。")
    if not np.isfinite(image).all():
        raise ValueError("输入图像必须全部为有限值。")
    if stride < 1 or top_k < 1 or exclusion_radius < 0.0:
        raise ValueError("stride 和 top_k 必须大于等于 1，exclusion_radius 不能为负。")

    reference = extract_center_patch(image, reference_center, size)

    # windows 的前两维对应滑窗位置，后两维是 patch 内部坐标。
    windows = sliding_window_view(image, (size, size))[::stride, ::stride]
    # 利用 ||P-R||^2 = ||P||^2 - 2<P,R> + ||R||^2，避免生成巨大差值数组。
    patch_energy = np.einsum("ijkl,ijkl->ij", windows, windows, optimize=True)
    cross_term = np.einsum("ijkl,kl->ij", windows, reference, optimize=True)
    element_count = size * size
    if normalize_patches:
        # 去均值并按标准差归一化，降低缓慢照明变化对相似度的支配。
        patch_sum = np.einsum("ijkl->ij", windows, optimize=True)
        patch_mean = patch_sum / element_count
        reference_mean = float(reference.mean())
        patch_variance = np.maximum(
            patch_energy / element_count - patch_mean**2, 0.0
        )
        reference_variance = max(
            float(np.mean(reference**2) - reference_mean**2), 0.0
        )
        denominator = np.sqrt(patch_variance * reference_variance)
        covariance = cross_term / element_count - patch_mean * reference_mean
        correlation = np.divide(
            covariance,
            denominator,
            out=np.zeros_like(covariance),
            where=denominator > np.finfo(float).eps,
        )
        mse_map = np.maximum(2.0 - 2.0 * np.clip(correlation, -1.0, 1.0), 0.0)
    else:
        mse_map = (
            patch_energy - 2.0 * cross_term + np.sum(reference**2)
        ) / element_count
        mse_map = np.maximum(mse_map, 0.0)

    grid_rows_all = np.arange(windows.shape[0])[:, None]
    grid_columns_all = np.arange(windows.shape[1])[None, :]
    center_rows = grid_rows_all * stride + size // 2
    center_columns = grid_columns_all * stride + size // 2
    excluded = (
        (center_rows - reference_center[0]) ** 2
        + (center_columns - reference_center[1]) ** 2
        < exclusion_radius**2
    )
    mse_map = np.where(excluded, np.inf, mse_map)
    available_count = int(np.isfinite(mse_map).sum())
    if available_count == 0:
        raise ValueError("排除参考点邻域后没有可用候选 patch。")
    selected_count = min(top_k, available_count)

    flat_mse = mse_map.ravel()
    # MSE 相同时按滑窗行优先索引排序，保证结果可复现。
    flat_indices = np.arange(flat_mse.size)
    order = np.lexsort((flat_indices, flat_mse))[:selected_count]
    grid_rows, grid_columns = np.unravel_index(order, mse_map.shape)

    selected = windows[grid_rows, grid_columns]
    patch_tensor = np.transpose(selected, (1, 2, 0)).copy()
    centers = np.column_stack(
        (grid_rows * stride + size // 2, grid_columns * stride + size // 2)
    ).astype(int)
    selected_mse = flat_mse[order]
    return patch_tensor, centers, selected_mse


def _mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """计算张量与矩阵的 mode-n 乘积。"""
    moved = np.moveaxis(tensor, mode, 0)
    product = matrix @ moved.reshape(moved.shape[0], -1)
    shaped = product.reshape((matrix.shape[0],) + moved.shape[1:])
    return np.moveaxis(shaped, 0, mode)


def hosvd_decompose(
    tensor: np.ndarray, ranks: tuple[int, int, int]
) -> dict:
    """使用三个模展开的截断 SVD 完成简化 HOSVD/Tucker 分解。"""
    tensor = np.asarray(tensor, dtype=np.float64)
    if tensor.ndim != 3 or not np.isfinite(tensor).all():
        raise ValueError("HOSVD 输入必须是有限的三阶张量。")
    if len(ranks) != 3 or any(rank < 1 for rank in ranks):
        raise ValueError("ranks 必须包含三个正整数。")
    effective_ranks = tuple(min(rank, size) for rank, size in zip(ranks, tensor.shape))
    factors = []
    for mode, rank in enumerate(effective_ranks):
        unfolding = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
        u, _, _ = np.linalg.svd(unfolding, full_matrices=False)
        factors.append(u[:, :rank])

    core = tensor.copy()
    for mode, factor in enumerate(factors):
        core = _mode_product(core, factor.T, mode)
    reconstruction = core.copy()
    for mode, factor in enumerate(factors):
        reconstruction = _mode_product(reconstruction, factor, mode)
    residual = tensor - reconstruction
    residual_energy = np.sqrt(np.mean(residual**2, axis=2))
    return {
        "ranks": effective_ranks,
        "factors": factors,
        "core": core,
        "reconstruction": reconstruction,
        "residual": residual,
        "residual_energy": residual_energy,
        "rmse": float(np.sqrt(np.mean(residual**2))),
    }


def visualize_selection(
    image: np.ndarray,
    reference_center: tuple[int, int],
    reference_patch: np.ndarray,
    patch_tensor: np.ndarray,
    centers: np.ndarray,
    mse: np.ndarray,
    output_dir: Path,
) -> list[plt.Figure]:
    """显示参考 patch、选中 patch，以及它们在原图中的位置。"""
    panels = [(reference_patch, "Reference patch")]
    panels.extend(
        (patch_tensor[:, :, index], f"#{index + 1}, MSE={mse[index]:.3e}")
        for index in range(patch_tensor.shape[2])
    )
    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    figure_patches, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    # 所有 patch 共用局部灰度范围，既保留可比性，也避免弱纹理区域显示成纯白或纯黑。
    value_min = float(min(reference_patch.min(), patch_tensor.min()))
    value_max = float(max(reference_patch.max(), patch_tensor.max()))
    for axis, (patch, title) in zip(axes, panels):
        axis.imshow(patch, cmap="gray", vmin=value_min, vmax=value_max)
        axis.set_title(title)
        axis.axis("off")
    for axis in axes[len(panels) :]:
        axis.axis("off")
    figure_patches.suptitle("Reference and selected similar patches")
    figure_patches.tight_layout()
    figure_patches.savefig(output_dir / "selected_patches.png", dpi=150, bbox_inches="tight")

    figure_positions, axis = plt.subplots(figsize=(9, 7))
    axis.imshow(image, cmap="gray")
    axis.scatter(centers[:, 1], centers[:, 0], s=28, facecolors="none", edgecolors="lime")
    axis.scatter(
        reference_center[1],
        reference_center[0],
        marker="x",
        s=90,
        color="red",
        label="Reference center",
    )
    axis.set_title("Selected patch centers")
    axis.legend()
    axis.axis("off")
    figure_positions.tight_layout()
    figure_positions.savefig(output_dir / "selected_locations.png", dpi=150, bbox_inches="tight")
    return [figure_patches, figure_positions]


def save_hosvd_overview(
    reference_patch: np.ndarray,
    patch_tensor: np.ndarray,
    hosvd: dict,
    output_dir: Path,
) -> plt.Figure:
    """保存局部 Patch Tensor 分解的 16:9 演示四联图。"""
    patch_mean = patch_tensor.mean(axis=2)
    low_rank_reference = hosvd["reconstruction"][:, :, 0]
    reference_limits = (float(reference_patch.min()), float(reference_patch.max()))
    mean_limits = (float(patch_mean.min()), float(patch_mean.max()))
    if reference_limits[0] == reference_limits[1]:
        reference_limits = (reference_limits[0], reference_limits[0] + 1.0)
    if mean_limits[0] == mean_limits[1]:
        mean_limits = (mean_limits[0], mean_limits[0] + 1.0)
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor="#111827")
    panels = [
        (reference_patch, "Reference patch (local scale)", "gray", reference_limits),
        (patch_mean, "Similar-patch mean (local scale)", "gray", mean_limits),
        (low_rank_reference, "HOSVD reference (same scale)", "gray", reference_limits),
        (hosvd["residual_energy"], "Tensor residual energy", "magma", None),
    ]
    for axis, (array, title, cmap, limits) in zip(axes.flat, panels):
        if limits is None:
            upper = max(float(np.percentile(array, 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap=cmap, vmin=0.0, vmax=upper)
        else:
            axis.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1])
        axis.set_title(title, color="white", fontsize=18, pad=10)
        axis.axis("off")
    rank_text = " × ".join(str(rank) for rank in hosvd["ranks"])
    figure.suptitle(
        f"Patch Tensor HOSVD | Tucker ranks {rank_text}",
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
    parser = argparse.ArgumentParser(description="从单帧图像构造相似 Patch Tensor")
    parser.add_argument("image", nargs="?", type=Path, default=Path("test.png"))
    parser.add_argument("--center-x", type=int, default=None, help="参考中心的 x/column")
    parser.add_argument("--center-y", type=int, default=None, help="参考中心的 y/row")
    parser.add_argument(
        "--auto-center",
        choices=("contrast", "brightest"),
        default="contrast",
        help="未给坐标时的演示参考点策略",
    )
    parser.add_argument("--size", type=int, default=15, help="正方形 patch 的奇数边长")
    parser.add_argument("--top-k", type=int, default=8, help="选择的相似 patch 数量")
    parser.add_argument("--stride", type=int, default=4, help="滑窗步长")
    parser.add_argument(
        "--exclusion-radius",
        type=float,
        default=15.0,
        help="排除参考中心附近候选的半径（像素）",
    )
    parser.add_argument(
        "--normalize-patches",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="匹配前对 patch 去均值并标准化",
    )
    parser.add_argument(
        "--tucker-ranks",
        nargs=3,
        type=int,
        default=[5, 5, 3],
        metavar=("ROW", "COLUMN", "PATCH"),
        help="局部 HOSVD 的三个 Tucker 秩",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = load_grayscale(args.image)
    if (args.center_x is None) != (args.center_y is None):
        raise ValueError("center-x 和 center-y 必须同时提供。")

    if args.center_x is None:
        if args.auto_center == "contrast":
            reference_center = highest_local_contrast_center(image, args.size)
            strategy_text = "局部异常对比度最高"
        else:
            reference_center = brightest_valid_center(image, args.size)
            strategy_text = "最亮"
        print(
            f"未指定参考点，自动选择{strategy_text}的合法像素 "
            f"(x, y)={reference_center[::-1]}"
        )
    else:
        reference_center = (args.center_y, args.center_x)

    patch_tensor, centers, mse = build_patch_tensor(
        image,
        reference_center,
        size=args.size,
        top_k=args.top_k,
        stride=args.stride,
        exclusion_radius=args.exclusion_radius,
        normalize_patches=args.normalize_patches,
    )
    reference_patch = extract_center_patch(image, reference_center, args.size)
    hosvd_input = np.concatenate((reference_patch[:, :, None], patch_tensor), axis=2)
    hosvd = hosvd_decompose(hosvd_input, tuple(args.tucker_ranks))
    output_base_dir = args.output_dir or (
        Path("输出") / "相似块张量" / {"test": "演示图", "clean": "无噪声", "ordinary_noise": "普通噪声", "complex_noise": "复杂噪声"}.get(args.image.stem, args.image.stem)
    )
    output_dir = create_run_dir(output_base_dir)

    np.save(output_dir / "original.npy", image)
    np.save(output_dir / "reference_patch.npy", reference_patch)
    np.save(output_dir / "patch_tensor.npy", patch_tensor)
    np.save(output_dir / "hosvd_input.npy", hosvd_input)
    np.save(output_dir / "centers.npy", centers)
    np.save(output_dir / "mse.npy", mse)
    np.save(output_dir / "hosvd_core.npy", hosvd["core"])
    np.save(output_dir / "low_rank_patch_tensor.npy", hosvd["reconstruction"])
    np.save(output_dir / "residual_patch_tensor.npy", hosvd["residual"])
    np.save(output_dir / "feature_score.npy", hosvd["residual_energy"])
    for mode, factor in enumerate(hosvd["factors"], start=1):
        np.save(output_dir / f"hosvd_factor_{mode}.npy", factor)
    plt.imsave(output_dir / "reference_patch.png", reference_patch, cmap="gray")
    plt.imsave(
        output_dir / "low_rank_patch.png",
        hosvd["reconstruction"][:, :, 0],
        cmap="gray",
        vmin=float(reference_patch.min()),
        vmax=float(reference_patch.max())
        if float(reference_patch.max()) > float(reference_patch.min())
        else float(reference_patch.min()) + 1.0,
    )
    plt.imsave(
        output_dir / "feature_score.png", hosvd["residual_energy"], cmap="magma"
    )

    figures = visualize_selection(
        image, reference_center, reference_patch, patch_tensor, centers, mse, output_dir
    )
    figures.append(save_hosvd_overview(reference_patch, hosvd_input, hosvd, output_dir))
    summary = {
        "source_path": str(args.image.resolve()),
        "run_directory": str(output_dir.resolve()),
        "input_dtype": "float64",
        "input_value_range": [float(image.min()), float(image.max())],
        "image_shape": list(image.shape),
        "reference_center_row_column": list(reference_center),
        "auto_center_strategy": args.auto_center if args.center_x is None else "manual",
        "patch_size": args.size,
        "stride": args.stride,
        "exclusion_radius": args.exclusion_radius,
        "normalize_patches": args.normalize_patches,
        "patch_tensor_shape": list(patch_tensor.shape),
        "hosvd_input_shape": list(hosvd_input.shape),
        "tucker_ranks": list(hosvd["ranks"]),
        "hosvd_reconstruction_rmse": hosvd["rmse"],
        "selected_centers_row_column": centers.tolist(),
        "selected_mse": mse.tolist(),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"原图 shape：{image.shape}")
    print(f"Patch Tensor shape：{patch_tensor.shape}")
    print("中心坐标格式：(row, column)")
    print(f"结果目录：{output_dir.resolve()}")
    if args.no_show:
        for figure in figures:
            plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
