"""将 Hankel 滑窗矩阵保留为空间四阶张量，并逆映射回图像。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .hankel_lifting import create_run_dir, hankel_lift, inverse_hankel, load_grayscale


def load_image(path: Path, max_side: int = 256) -> np.ndarray:
    """以 float64 读取图像；大图可缩放以控制张量分解开销。"""
    image = load_grayscale(path)
    if image.size == 0 or not np.isfinite(image).all():
        raise ValueError("输入图像必须非空且全部为有限值。")
    if max_side < 0:
        raise ValueError("max_side 不能为负。")
    if max_side and max(image.shape) > max_side:
        scale = max_side / max(image.shape)
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        image = np.asarray(
            Image.fromarray(np.asarray(image, dtype=np.float32), mode="F").resize(
                size, Image.Resampling.LANCZOS
            ),
            dtype=np.float64,
        )
    return image


def lift_image_tensor(
    image: np.ndarray, patch_height: int, patch_width: int, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """矩阵列对应 patch；重排为 (patch_row, patch_col, grid_row, grid_col)。"""
    matrix, positions = hankel_lift(image, patch_height, patch_width, stride)
    grid_rows = len(range(0, image.shape[0] - patch_height + 1, stride))
    grid_cols = len(range(0, image.shape[1] - patch_width + 1, stride))
    tensor = matrix.T.reshape(grid_rows, grid_cols, patch_height, patch_width)
    return np.transpose(tensor, (2, 3, 0, 1)).copy(), positions


def inverse_image_tensor(
    tensor: np.ndarray,
    positions: np.ndarray,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """先恢复 Hankel 矩阵列，再对重叠 patch 求平均。"""
    if tensor.ndim != 4 or tensor.shape[2] * tensor.shape[3] != len(positions):
        raise ValueError("四阶张量与 positions 不匹配。")
    patch_height, patch_width = tensor.shape[:2]
    matrix = tensor.transpose(2, 3, 0, 1).reshape(-1, patch_height * patch_width).T
    return inverse_hankel(matrix, positions, image_shape, (patch_height, patch_width))


def mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """张量沿指定 mode 与矩阵相乘：新 mode 长度等于矩阵行数。"""
    if matrix.ndim != 2 or matrix.shape[1] != tensor.shape[mode]:
        raise ValueError("mode 乘法的维度不匹配。")
    product = np.tensordot(matrix, tensor, axes=(1, mode))
    return np.moveaxis(product, 0, mode)


def _image_range(image: np.ndarray) -> tuple[float, float]:
    minimum, maximum = float(image.min()), float(image.max())
    if minimum >= 0:
        return 0.0, maximum if maximum > 0.0 else 1.0
    if minimum == maximum:
        return minimum - 1.0, maximum + 1.0
    return minimum, maximum


def _preview(
    array: np.ndarray, value_range: tuple[float, float] | None = None, signed: bool = False
) -> np.ndarray:
    if signed:
        limit = max(float(np.percentile(np.abs(array), 99.5)), np.finfo(float).eps)
        scaled = 127.5 + 127.5 * array / limit
    else:
        minimum, maximum = value_range or _image_range(array)
        scaled = 255.0 * (array - minimum) / (maximum - minimum)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def save_run(
    image: np.ndarray,
    tensor: np.ndarray,
    low_rank_tensor: np.ndarray,
    positions: np.ndarray,
    output_dir: Path,
    summary: dict,
    title: str,
    show: bool = False,
) -> dict:
    """保存可计算数组与仅供观察的 PNG；不附加 gamma 增强。"""
    background, counts = inverse_image_tensor(low_rank_tensor, positions, image.shape)
    covered = counts > 0
    background = np.where(covered, background, image)
    residual = image - background
    feature_score = np.abs(residual)
    positive_response = np.maximum(residual, 0.0)
    arrays = {
        "original": image,
        "lifted_tensor": tensor,
        "low_rank_tensor": low_rank_tensor,
        "positions": positions,
        "background": background,
        "residual": residual,
        "feature_score": feature_score,
        "positive_response": positive_response,
        "counts": counts,
    }
    for name, array in arrays.items():
        np.save(output_dir / f"{name}.npy", array)

    image_range = _image_range(image)
    Image.fromarray(_preview(image, image_range)).save(output_dir / "original.png")
    Image.fromarray(_preview(background, image_range)).save(output_dir / "background.png")
    Image.fromarray(_preview(residual, signed=True)).save(output_dir / "residual.png")
    Image.fromarray(_preview(feature_score)).save(output_dir / "feature_score.png")
    Image.fromarray(_preview(positive_response)).save(output_dir / "positive_response.png")

    figure, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor="#111827")
    panels = [
        (image, "Input", "gray", image_range),
        (background, "Inverse-lifted background", "gray", image_range),
        (residual, "Signed residual X - B", "gray", "signed"),
        (positive_response, "Positive response max(X - B, 0)", "magma", None),
    ]
    for axis, (array, label, cmap, limits) in zip(axes.flat, panels):
        if limits == "signed":
            bound = max(float(np.percentile(np.abs(array), 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap=cmap, vmin=-bound, vmax=bound)
        elif limits is None:
            upper = max(float(np.percentile(array, 99.5)), np.finfo(float).eps)
            axis.imshow(array, cmap=cmap, vmin=0.0, vmax=upper)
        else:
            axis.imshow(array, cmap=cmap, vmin=limits[0], vmax=limits[1])
        axis.set_title(label, color="white", fontsize=15, pad=8)
        axis.axis("off")
    figure.suptitle(title, color="white", fontsize=22, fontweight="bold")
    figure.subplots_adjust(left=0.03, right=0.97, bottom=0.04, top=0.88, wspace=0.1, hspace=0.2)
    figure.savefig(output_dir / "ppt_overview.png", dpi=160, facecolor=figure.get_facecolor())
    if show:
        plt.show()
    plt.close(figure)

    summary.update(
        {
            "tensor_shape": list(tensor.shape),
            "coverage_ratio": float(np.mean(covered)),
            "lifted_relative_error": float(
                np.linalg.norm(tensor - low_rank_tensor)
                / max(np.linalg.norm(tensor), np.finfo(float).eps)
            ),
        }
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
