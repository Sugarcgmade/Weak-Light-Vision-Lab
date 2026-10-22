"""Hankel 滑窗升维之后执行四阶 Tucker/HOSVD 低秩近似。"""

import argparse
import sys
from pathlib import Path

import numpy as np

TENSOR_ROOT = Path(__file__).resolve().parents[1]
if str(TENSOR_ROOT) not in sys.path:
    sys.path.insert(0, str(TENSOR_ROOT))

from 汉克尔提升.tensor_lifting import (  # noqa: E402
    create_run_dir,
    inverse_image_tensor,
    lift_image_tensor,
    load_image,
    mode_product,
    save_run,
)


def hosvd(tensor: np.ndarray, ranks: tuple[int, int, int, int]) -> dict:
    """各 mode 展开后取前 r 个左奇异向量，再投影成 Tucker core。"""
    if tensor.ndim != 4 or not np.isfinite(tensor).all():
        raise ValueError("输入必须是有限的四阶张量。")
    if len(ranks) != 4 or any(not 1 <= rank <= size for rank, size in zip(ranks, tensor.shape)):
        raise ValueError("四个 Tucker 秩必须分别位于对应 mode 的 1 到维度上限之间。")

    factors = []
    spectra = []
    for mode, rank in enumerate(ranks):
        # mode-n 展开：第 n 个轴为行，其余轴按原顺序展平为列。
        unfolding = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
        u, singular_values, _ = np.linalg.svd(unfolding, full_matrices=False)
        factors.append(u[:, :rank])
        spectra.append(singular_values)

    core = tensor
    for mode, factor in enumerate(factors):
        core = mode_product(core, factor.T, mode)
    approximation = core
    for mode, factor in enumerate(factors):
        approximation = mode_product(approximation, factor, mode)
    energy = float(
        np.sum(approximation**2) / max(np.sum(tensor**2), np.finfo(float).eps)
    )
    return {
        "core": core,
        "factors": factors,
        "mode_singular_values": spectra,
        "approximation": approximation,
        "retained_tensor_energy": energy,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hankel lifting + Tucker/HOSVD 图像分解")
    parser.add_argument("image", type=Path, help="输入 PNG/TIFF/JPEG 图像")
    parser.add_argument("--patch-height", type=int, default=8)
    parser.add_argument("--patch-width", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--ranks", nargs=4, type=int, default=[2, 2, 2, 2], metavar=("RH", "RW", "RY", "RX"))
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
    ranks = tuple(args.ranks)
    decomposition = hosvd(tensor, ranks)
    output_base = args.output_dir or Path("输出/汉克尔塔克分解") / {"test": "演示图", "clean": "无噪声", "ordinary_noise": "普通噪声", "complex_noise": "复杂噪声"}.get(args.image.stem, args.image.stem)
    output_dir = create_run_dir(output_base)
    np.save(output_dir / "core.npy", decomposition["core"])
    for mode, (factor, singular_values) in enumerate(
        zip(decomposition["factors"], decomposition["mode_singular_values"]), start=1
    ):
        np.save(output_dir / f"factor_{mode}.npy", factor)
        np.save(output_dir / f"mode_{mode}_singular_values.npy", singular_values)
    summary = save_run(
        image,
        tensor,
        decomposition["approximation"],
        positions,
        output_dir,
        {
            "method": "hankel_tucker",
            "source_path": str(args.image.resolve()),
            "run_directory": str(output_dir.resolve()),
            "input_dtype": "float64",
            "image_shape": list(image.shape),
            "input_value_range": [float(image.min()), float(image.max())],
            "patch_shape": [args.patch_height, args.patch_width],
            "stride": args.stride,
            "max_side": args.max_side,
            "ranks": list(ranks),
            "retained_tensor_energy": decomposition["retained_tensor_energy"],
        },
        f"Hankel lifting + Tucker | ranks {ranks}",
        show=not args.no_show,
    )
    print(f"输出目录：{output_dir.resolve()}")
    print(
        f"提升张量 {tensor.shape}，保留平方范数比例 "
        f"{summary['retained_tensor_energy']:.4%}，覆盖率 {summary['coverage_ratio']:.4%}"
    )


if __name__ == "__main__":
    main()
