"""把单帧二维灰度图像构造成 patch/Hankel lifting 矩阵。"""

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
        image = np.asarray(source).astype(np.float64)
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


def hankel_lift(
    image: np.ndarray,
    patch_height: int = 8,
    patch_width: int = 8,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """按行优先顺序扫描 patch，返回 lifting 矩阵及每列的左上角位置。"""
    if image.ndim != 2:
        raise ValueError("输入必须是二维灰度图像。")
    if patch_height < 1 or patch_width < 1 or stride < 1:
        raise ValueError("patch 尺寸和 stride 必须大于等于 1。")
    if patch_height > image.shape[0] or patch_width > image.shape[1]:
        raise ValueError("patch 尺寸不能大于图像尺寸。")

    # windows.shape = (滑窗行数, 滑窗列数, patch_height, patch_width)。
    windows = sliding_window_view(image, (patch_height, patch_width))[::stride, ::stride]

    # C-order 保证先从左到右，再从上到下；每个展平 patch 成为 H 的一列。
    patches = windows.reshape(-1, patch_height * patch_width)
    hankel_matrix = patches.T.copy()

    top_rows = np.arange(0, image.shape[0] - patch_height + 1, stride)
    left_columns = np.arange(0, image.shape[1] - patch_width + 1, stride)
    row_grid, column_grid = np.meshgrid(top_rows, left_columns, indexing="ij")
    positions = np.column_stack((row_grid.ravel(), column_grid.ravel())).astype(int)
    return hankel_matrix, positions


def select_rank_by_energy(singular_values: np.ndarray, threshold: float) -> int:
    """选择累计平方奇异值能量首次达到阈值的秩。"""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("energy_threshold 必须位于 (0, 1]。")
    energy = singular_values**2
    total = float(energy.sum())
    if total == 0.0:
        return 1
    return int(np.searchsorted(np.cumsum(energy) / total, threshold) + 1)


def low_rank_hankel(
    hankel_matrix: np.ndarray,
    rank: int | None = None,
    energy_threshold: float = 0.99,
) -> dict:
    """对 lifting 矩阵做截断 SVD，返回低秩表示与保留能量。"""
    matrix = np.asarray(hankel_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.size == 0 or not np.isfinite(matrix).all():
        raise ValueError("Hankel 矩阵必须是非空有限二维数组。")
    u, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    selected_rank = rank or select_rank_by_energy(singular_values, energy_threshold)
    if not 1 <= selected_rank <= len(singular_values):
        raise ValueError(f"rank 必须位于 1 到 {len(singular_values)} 之间。")
    low_rank = (u[:, :selected_rank] * singular_values[:selected_rank]) @ vt[:selected_rank]
    retained_energy = float(
        np.sum(singular_values[:selected_rank] ** 2)
        / max(np.sum(singular_values**2), np.finfo(float).eps)
    )
    return {
        "matrix": low_rank,
        "rank": selected_rank,
        "singular_values": singular_values,
        "retained_energy": retained_energy,
    }


def inverse_hankel(
    hankel_matrix: np.ndarray,
    positions: np.ndarray,
    image_shape: tuple[int, int],
    patch_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """把列 patch 重叠累加并按覆盖次数平均回二维图像。"""
    patch_height, patch_width = patch_shape
    expected_rows = patch_height * patch_width
    if hankel_matrix.shape != (expected_rows, len(positions)):
        raise ValueError("Hankel 矩阵尺寸与 positions/patch_shape 不一致。")
    accumulation = np.zeros(image_shape, dtype=np.float64)
    counts = np.zeros(image_shape, dtype=np.int64)
    for column, (top, left) in enumerate(positions):
        patch = hankel_matrix[:, column].reshape(patch_shape)
        accumulation[top : top + patch_height, left : left + patch_width] += patch
        counts[top : top + patch_height, left : left + patch_width] += 1
    reconstruction = np.divide(
        accumulation,
        counts,
        out=np.zeros_like(accumulation),
        where=counts > 0,
    )
    return reconstruction, counts


def derive_image_outputs(
    image: np.ndarray,
    low_rank_matrix: np.ndarray,
    positions: np.ndarray,
    patch_shape: tuple[int, int],
    detail_gain: float = 1.5,
    gamma: float = 0.75,
) -> dict:
    """逆 lifting 得到低秩背景，并构造全图残差响应和演示增强。"""
    if detail_gain < 0.0 or not 0.0 < gamma <= 1.0:
        raise ValueError("detail_gain 必须非负，gamma 必须位于 (0, 1]。")
    background, counts = inverse_hankel(
        low_rank_matrix, positions, image.shape, patch_shape
    )
    covered = counts > 0
    background = np.where(covered, background, image)
    detail = image - background
    feature_score = np.abs(detail)
    minimum = float(image.min())
    maximum = float(image.max())
    if maximum == minimum:
        maximum = minimum + 1.0
    scale = maximum - minimum
    normalized = np.clip((background - minimum) / scale, 0.0, 1.0)
    brightened = minimum + scale * normalized**gamma
    enhanced = np.clip(brightened + detail_gain * detail, minimum, maximum)
    return {
        "background": background,
        "detail": detail,
        "feature_score": feature_score,
        "enhanced": enhanced,
        "counts": counts,
        "coverage_ratio": float(np.mean(covered)),
    }


def visualize_hankel(
    image: np.ndarray,
    hankel_matrix: np.ndarray,
    output_dir: Path,
    max_display_columns: int = 2000,
) -> plt.Figure:
    """绘制原图和 lifting 矩阵；矩阵过宽时只对列做均匀抽样显示。"""
    if max_display_columns < 1:
        raise ValueError("max_display_columns 必须大于等于 1。")

    column_count = hankel_matrix.shape[1]
    if column_count > max_display_columns:
        indices = np.linspace(0, column_count - 1, max_display_columns, dtype=int)
        displayed = hankel_matrix[:, indices]
        display_note = f"displayed {max_display_columns}/{column_count} columns"
    else:
        displayed = hankel_matrix
        display_note = f"all {column_count} columns"

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(f"Original image {image.shape}")
    axes[0].axis("off")
    matrix_view = axes[1].imshow(displayed, cmap="gray", aspect="auto")
    axes[1].set_title(f"Hankel matrix {hankel_matrix.shape}\n{display_note}")
    axes[1].set_xlabel("Patch index")
    axes[1].set_ylabel("Flattened patch element")
    figure.colorbar(matrix_view, ax=axes[1], fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_dir / "hankel_matrix.png", dpi=150, bbox_inches="tight")
    return figure


def save_ppt_overview(
    image: np.ndarray,
    hankel_matrix: np.ndarray,
    decomposition: dict,
    feature: dict,
    output_dir: Path,
    max_display_columns: int = 2000,
) -> plt.Figure:
    """保存 lifting—低秩背景—残差的四联图。"""
    column_count = hankel_matrix.shape[1]
    if column_count > max_display_columns:
        indices = np.linspace(0, column_count - 1, max_display_columns, dtype=int)
        displayed = hankel_matrix[:, indices]
    else:
        displayed = hankel_matrix
    image_min = float(image.min())
    image_max = float(image.max())
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor="#111827")
    axes[0, 0].imshow(image, cmap="gray", vmin=image_min, vmax=image_max)
    axes[0, 0].set_title("Original", color="white", fontsize=18, pad=10)
    axes[0, 1].imshow(displayed, cmap="gray", aspect="auto")
    axes[0, 1].set_title("Hankel lifted patches", color="white", fontsize=18, pad=10)
    axes[1, 0].imshow(
        feature["background"], cmap="gray", vmin=image_min, vmax=image_max
    )
    axes[1, 0].set_title(
        f"Rank-{decomposition['rank']} inverse-lifted background",
        color="white",
        fontsize=18,
        pad=10,
    )
    upper = max(
        float(np.percentile(feature["feature_score"], 99.5)), np.finfo(float).eps
    )
    axes[1, 1].imshow(
        feature["feature_score"], cmap="magma", vmin=0.0, vmax=upper
    )
    axes[1, 1].set_title("Residual response |X - B|", color="white", fontsize=18, pad=10)
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle(
        f"Hankel low-rank separation | retained energy {decomposition['retained_energy']:.2%}",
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
    parser = argparse.ArgumentParser(description="单帧图像 Hankel lifting")
    parser.add_argument("image", nargs="?", type=Path, default=Path("test.png"))
    parser.add_argument("--patch-height", type=int, default=8)
    parser.add_argument("--patch-width", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--rank", type=int, default=None, help="Hankel 背景秩；默认按能量选择")
    parser.add_argument("--energy-threshold", type=float, default=0.99)
    parser.add_argument("--detail-gain", type=float, default=1.5)
    parser.add_argument("--gamma", type=float, default=0.75)
    parser.add_argument("--max-display-columns", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = load_grayscale(args.image)
    hankel_matrix, positions = hankel_lift(
        image,
        patch_height=args.patch_height,
        patch_width=args.patch_width,
        stride=args.stride,
    )
    decomposition = low_rank_hankel(
        hankel_matrix,
        rank=args.rank,
        energy_threshold=args.energy_threshold,
    )
    feature = derive_image_outputs(
        image,
        decomposition["matrix"],
        positions,
        (args.patch_height, args.patch_width),
        detail_gain=args.detail_gain,
        gamma=args.gamma,
    )
    output_base_dir = args.output_dir or (
        Path("输出") / "汉克尔提升" / {"test": "演示图", "clean": "无噪声", "ordinary_noise": "普通噪声", "complex_noise": "复杂噪声"}.get(args.image.stem, args.image.stem)
    )
    output_dir = create_run_dir(output_base_dir)

    np.save(output_dir / "original.npy", image)
    np.save(output_dir / "hankel_matrix.npy", hankel_matrix)
    np.save(output_dir / "positions.npy", positions)
    np.save(output_dir / "singular_values.npy", decomposition["singular_values"])
    np.save(output_dir / "low_rank_hankel.npy", decomposition["matrix"])
    for name in ("background", "detail", "feature_score", "enhanced", "counts"):
        np.save(output_dir / f"{name}.npy", feature[name])
    image_min = float(image.min())
    image_max = float(image.max())
    plt.imsave(
        output_dir / "background.png",
        feature["background"],
        cmap="gray",
        vmin=image_min,
        vmax=image_max,
    )
    detail_limit = max(float(np.max(np.abs(feature["detail"]))), np.finfo(float).eps)
    plt.imsave(
        output_dir / "detail.png",
        feature["detail"],
        cmap="gray",
        vmin=-detail_limit,
        vmax=detail_limit,
    )
    plt.imsave(output_dir / "feature_score.png", feature["feature_score"], cmap="magma")
    plt.imsave(
        output_dir / "enhanced.png",
        feature["enhanced"],
        cmap="gray",
        vmin=image_min,
        vmax=image_max,
    )
    figure = visualize_hankel(
        image, hankel_matrix, output_dir, max_display_columns=args.max_display_columns
    )
    ppt_figure = save_ppt_overview(
        image,
        hankel_matrix,
        decomposition,
        feature,
        output_dir,
        max_display_columns=args.max_display_columns,
    )

    summary = {
        "source_path": str(args.image.resolve()),
        "run_directory": str(output_dir.resolve()),
        "input_dtype": "float64",
        "input_value_range": [float(image.min()), float(image.max())],
        "image_shape": list(image.shape),
        "patch_shape": [args.patch_height, args.patch_width],
        "stride": args.stride,
        "selected_rank": decomposition["rank"],
        "retained_energy": decomposition["retained_energy"],
        "energy_threshold": args.energy_threshold,
        "detail_gain": args.detail_gain,
        "gamma": args.gamma,
        "coverage_ratio": feature["coverage_ratio"],
        "hankel_shape": list(hankel_matrix.shape),
        "position_format": "(top_row, left_column)",
        "scan_order": "row-major: left-to-right, then top-to-bottom",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"原图 shape：{image.shape}")
    print(f"Hankel matrix shape：{hankel_matrix.shape}")
    print(f"positions shape：{positions.shape}")
    print("positions 格式：(top_row, left_column)")
    print(f"结果目录：{output_dir.resolve()}")
    if args.no_show:
        plt.close(figure)
        plt.close(ppt_figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
