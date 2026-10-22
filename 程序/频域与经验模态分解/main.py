"""运行 2D FFT 和 2D BEMD 图像分解实验。"""

import argparse
import json
import secrets
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from emd2_decomposition import decompose_bemd, derive_bemd_features, save_bemd_results
from fft2_decomposition import decompose_fft2, save_fft2_results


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
        grayscale = image
    elif image.ndim == 3 and image.shape[2] >= 3:
        grayscale = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    elif image.ndim == 3 and image.shape[2] == 1:
        grayscale = image[..., 0]
    else:
        raise ValueError(f"不支持的图像 shape：{image.shape}")
    if grayscale.size == 0 or not np.isfinite(grayscale).all():
        raise ValueError("输入图像必须非空且全部为有限值。")
    return grayscale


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


def resize_for_bemd(image: np.ndarray, max_side: int) -> np.ndarray:
    """可选缩小 BEMD 输入；max_side=0 时保持原始分辨率。"""
    if max_side == 0 or max(image.shape) <= max_side:
        return image.copy()
    if max_side < 16:
        raise ValueError("emd_max_side 应为 0 或不小于 16。")

    height, width = image.shape
    scale = max_side / max(height, width)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    # Pillow 的 F 模式以 float32 插值，但不会把高位深或浮点值量化到 uint8。
    pil_image = Image.fromarray(np.asarray(image, dtype=np.float32), mode="F")
    resized = pil_image.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D FFT 与 2D BEMD 灰度图像分解")
    parser.add_argument("image", type=Path, help="输入图像路径")
    parser.add_argument(
        "--method",
        choices=("all", "fft", "emd"),
        default="all",
        help="运行全部方法或只运行一种方法（默认：all）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录；默认使用 输出/频域与经验模态分解/<图像名>",
    )
    parser.add_argument("--low-ratio", type=float, default=0.10, help="FFT 低频截止比例")
    parser.add_argument("--high-ratio", type=float, default=0.30, help="FFT 高频起始比例")
    parser.add_argument(
        "--fft-filter",
        choices=("hard", "butterworth"),
        default="butterworth",
        help="FFT 频带类型；默认软 Butterworth 分频",
    )
    parser.add_argument("--fft-filter-order", type=int, default=4, help="Butterworth 阶数")
    parser.add_argument("--emd-imfs", type=int, default=3, help="最多提取的 BIMF 数量")
    parser.add_argument("--emd-siftings", type=int, default=8, help="每个 BIMF 最多筛分次数")
    parser.add_argument(
        "--emd-stop-threshold",
        type=float,
        default=0.05,
        help="BEMD 筛分停止阈值",
    )
    parser.add_argument(
        "--emd-max-extrema",
        type=int,
        default=4000,
        help="每张包络面最多使用的内部极值点数",
    )
    parser.add_argument(
        "--emd-max-side",
        type=int,
        default=0,
        help="BEMD 输入最长边；0 表示保持原始分辨率",
    )
    parser.add_argument(
        "--emd-feature-imfs",
        nargs="+",
        type=int,
        default=[1, 2],
        help="用于细节与特征响应的 BIMF 编号（从 1 开始）",
    )
    parser.add_argument("--no-show", action="store_true", help="保存结果但不弹出显示窗口")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = load_grayscale(args.image)
    output_base_dir = args.output_dir or (
        Path("输出") / "频域与经验模态分解" / {"test": "演示图", "clean": "无噪声", "ordinary_noise": "普通噪声", "complex_noise": "复杂噪声"}.get(args.image.stem, args.image.stem)
    )
    output_dir = create_run_dir(output_base_dir)
    figures = []

    print(f"输入图像：{args.image}，灰度尺寸：{image.shape[1]} x {image.shape[0]}")

    if args.method in ("all", "fft"):
        fft_result = decompose_fft2(
            image,
            args.low_ratio,
            args.high_ratio,
            filter_kind=args.fft_filter,
            filter_order=args.fft_filter_order,
        )
        fft_dir = output_dir / "二维傅里叶分解"
        figures.append(save_fft2_results(image, fft_result, fft_dir))
        summary = {
            "source_path": str(args.image.resolve()),
            "run_directory": str(output_dir.resolve()),
            "input_dtype": "float64",
            "input_value_range": [float(image.min()), float(image.max())],
            "parameters": {
                "low_ratio": args.low_ratio,
                "high_ratio": args.high_ratio,
                "filter_kind": args.fft_filter,
                "filter_order": args.fft_filter_order,
            },
            "shape": list(image.shape),
            "low_ratio": args.low_ratio,
            "high_ratio": args.high_ratio,
            "low_cutoff": fft_result["low_cutoff"],
            "high_cutoff": fft_result["high_cutoff"],
            "rmse": fft_result["rmse"],
            "max_abs_error": fft_result["max_abs_error"],
        }
        (fft_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            "FFT 重构："
            f"RMSE={fft_result['rmse']:.3e}, "
            f"最大绝对误差={fft_result['max_abs_error']:.3e}"
        )

    if args.method in ("all", "emd"):
        emd_image = resize_for_bemd(image, args.emd_max_side)
        if emd_image.shape != image.shape:
            print(
                "BEMD 为控制二维插值耗时，将输入缩放为："
                f"{emd_image.shape[1]} x {emd_image.shape[0]}"
            )
        emd_result = decompose_bemd(
            emd_image,
            max_imfs=args.emd_imfs,
            max_siftings=args.emd_siftings,
            stop_threshold=args.emd_stop_threshold,
            max_extrema=args.emd_max_extrema,
        )
        available_feature_imfs = [
            index
            for index in args.emd_feature_imfs
            if 1 <= index <= len(emd_result["bimfs"])
        ]
        if available_feature_imfs:
            emd_result = derive_bemd_features(
                emd_image,
                emd_result,
                feature_imfs=available_feature_imfs,
            )
        else:
            print("BEMD 未得到可用于特征响应的候选 BIMF。")
        emd_dir = output_dir / "二维经验模态分解"
        figures.append(save_bemd_results(emd_image, emd_result, emd_dir))
        summary = {
            "source_path": str(args.image.resolve()),
            "run_directory": str(output_dir.resolve()),
            "input_dtype": "float64",
            "input_value_range_before_resize": [float(image.min()), float(image.max())],
            "input_value_range": [float(emd_image.min()), float(emd_image.max())],
            "original_shape": list(image.shape),
            "shape": list(emd_image.shape),
            "bimf_count": len(emd_result["bimfs"]),
            "sifting_counts": emd_result["sifting_counts"],
            "candidate_diagnostics": emd_result["candidate_diagnostics"],
            "max_imfs": args.emd_imfs,
            "max_siftings": args.emd_siftings,
            "stop_threshold": args.emd_stop_threshold,
            "max_extrema": args.emd_max_extrema,
            "emd_max_side": args.emd_max_side,
            "feature_imfs": available_feature_imfs,
            "rmse": emd_result["rmse"],
            "max_abs_error": emd_result["max_abs_error"],
        }
        (emd_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"BEMD 输出 {len(emd_result['bimfs'])} 个候选分量，"
            f"每个 BIMF 的筛分次数={emd_result['sifting_counts']}"
        )
        for index, diagnostic in enumerate(emd_result["candidate_diagnostics"], start=1):
            state = "converged" if diagnostic["converged"] else "truncated"
            print(
                f"  候选 {index}: {state}, 原因={diagnostic['stop_reason']}, "
                f"最终相对变化={diagnostic['final_relative_change']:.3e}, "
                f"包络均值相对范数={diagnostic['final_envelope_mean_relative_norm']:.3e}"
            )
        print(
            "BEMD 重构："
            f"RMSE={emd_result['rmse']:.3e}, "
            f"最大绝对误差={emd_result['max_abs_error']:.3e}"
        )

    print(f"结果目录：{output_dir.resolve()}")
    if args.no_show:
        for figure in figures:
            plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
