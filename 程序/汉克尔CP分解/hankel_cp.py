"""Hankel 滑窗升维之后执行四阶 CP-ALS 低秩近似。"""

import argparse
import sys
from pathlib import Path

import numpy as np

TENSOR_ROOT = Path(__file__).resolve().parents[1]
if str(TENSOR_ROOT) not in sys.path:
    sys.path.insert(0, str(TENSOR_ROOT))

from 汉克尔提升.tensor_lifting import (  # noqa: E402
    create_run_dir,
    lift_image_tensor,
    load_image,
    save_run,
)


def _khatri_rao(factors: list[np.ndarray]) -> np.ndarray:
    """逐列 Kronecker 积，行顺序匹配 NumPy 的 C-order mode 展开。"""
    product = factors[0]
    for factor in factors[1:]:
        product = np.einsum("ir,jr->ijr", product, factor).reshape(-1, product.shape[1])
    return product


def reconstruct_cp(factors: list[np.ndarray]) -> np.ndarray:
    """四阶 CP 模型：T ≈ Σ_r a_r ⊗ b_r ⊗ c_r ⊗ d_r。"""
    if len(factors) != 4:
        raise ValueError("本方法要求四个因子矩阵。")
    return np.einsum("ir,jr,kr,lr->ijkl", *factors, optimize=True)


def cp_als(
    tensor: np.ndarray,
    rank: int = 2,
    max_iter: int = 50,
    tolerance: float = 1e-6,
    ridge: float = 1e-8,
) -> dict:
    """以各 mode 的 SVD 初始化，交替最小二乘更新四个因子。"""
    if tensor.ndim != 4 or not np.isfinite(tensor).all():
        raise ValueError("输入必须是有限的四阶张量。")
    if not 1 <= rank <= min(tensor.shape):
        raise ValueError("CP rank 必须位于 1 到最短 mode 长度之间。")
    if max_iter < 1 or tolerance <= 0.0 or ridge < 0.0:
        raise ValueError("max_iter 必须为正，tolerance 必须为正，ridge 不能为负。")

    factors = []
    for mode in range(4):
        unfolding = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
        u, _, _ = np.linalg.svd(unfolding, full_matrices=False)
        factors.append(u[:, :rank].copy())

    errors = []
    norm = max(float(np.linalg.norm(tensor)), np.finfo(float).eps)
    for _ in range(max_iter):
        for mode in range(4):
            others = [factors[index] for index in range(4) if index != mode]
            khatri_rao = _khatri_rao(others)
            unfolding = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
            gram = np.ones((rank, rank), dtype=np.float64)
            for factor in others:
                gram *= factor.T @ factor
            # 微小岭项只用于避免近共线因子使正规方程奇异。
            regularized = gram + ridge * max(float(np.trace(gram)) / rank, 1.0) * np.eye(rank)
            factors[mode] = np.linalg.solve(regularized, (unfolding @ khatri_rao).T).T

        approximation = reconstruct_cp(factors)
        error = float(np.linalg.norm(tensor - approximation) / norm)
        if not np.isfinite(error):
            raise ArithmeticError("CP-ALS 产生非有限误差。")
        errors.append(error)
        if len(errors) > 1 and abs(errors[-2] - error) <= tolerance * max(errors[-2], np.finfo(float).eps):
            break

    weights = np.ones(rank, dtype=np.float64)
    normalized_factors = []
    for factor in factors:
        norms = np.linalg.norm(factor, axis=0)
        safe_norms = np.where(norms > 0, norms, 1.0)
        weights *= norms
        normalized_factors.append(factor / safe_norms)
    fit_fraction = float(max(0.0, 1.0 - errors[-1] ** 2))
    return {
        "approximation": approximation,
        "factors": normalized_factors,
        "weights": weights,
        "relative_errors": errors,
        "fit_fraction": fit_fraction,
        "iterations": len(errors),
        "converged": len(errors) < max_iter,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hankel lifting + CP-ALS 图像分解")
    parser.add_argument("image", type=Path, help="输入 PNG/TIFF/JPEG 图像")
    parser.add_argument("--patch-height", type=int, default=8)
    parser.add_argument("--patch-width", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--rank", type=int, default=2, help="CP 成分数")
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--max-side", type=int, default=256, help="最长边；0 表示不缩放")
    parser.add_argument("--output-dir", type=Path, default=None, help="输出基目录，每次新建 运行_* 子目录")
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = load_image(args.image, args.max_side)
    tensor, positions = lift_image_tensor(
        image, args.patch_height, args.patch_width, args.stride
    )
    decomposition = cp_als(
        tensor,
        rank=args.rank,
        max_iter=args.max_iter,
        tolerance=args.tolerance,
        ridge=args.ridge,
    )
    output_base = args.output_dir or Path("输出/汉克尔CP分解") / {"test": "演示图", "clean": "无噪声", "ordinary_noise": "普通噪声", "complex_noise": "复杂噪声"}.get(args.image.stem, args.image.stem)
    output_dir = create_run_dir(output_base)
    np.save(output_dir / "weights.npy", decomposition["weights"])
    np.save(output_dir / "relative_errors.npy", decomposition["relative_errors"])
    for mode, factor in enumerate(decomposition["factors"], start=1):
        np.save(output_dir / f"factor_{mode}.npy", factor)
    summary = save_run(
        image,
        tensor,
        decomposition["approximation"],
        positions,
        output_dir,
        {
            "method": "hankel_cp",
            "source_path": str(args.image.resolve()),
            "run_directory": str(output_dir.resolve()),
            "input_dtype": "float64",
            "image_shape": list(image.shape),
            "input_value_range": [float(image.min()), float(image.max())],
            "patch_shape": [args.patch_height, args.patch_width],
            "stride": args.stride,
            "max_side": args.max_side,
            "rank": args.rank,
            "max_iter": args.max_iter,
            "tolerance": args.tolerance,
            "ridge": args.ridge,
            "iterations": decomposition["iterations"],
            "converged": decomposition["converged"],
            "fit_fraction": decomposition["fit_fraction"],
            "final_relative_error": decomposition["relative_errors"][-1],
        },
        f"Hankel lifting + CP-ALS | rank {args.rank}",
        show=not args.no_show,
    )
    print(f"输出目录：{output_dir.resolve()}")
    print(
        f"提升张量 {tensor.shape}，迭代 {summary['iterations']} 次，"
        f"相对误差 {summary['final_relative_error']:.4%}，覆盖率 {summary['coverage_ratio']:.4%}"
    )


if __name__ == "__main__":
    main()
