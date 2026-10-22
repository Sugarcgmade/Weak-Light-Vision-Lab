"""审查修复的轻量回归测试；从仓库根运行。"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from 程序.检查.test_decomposition_benchmark import DecompositionBenchmarkTests

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, relative_path: str):
    """按文件路径加载彼此独立的教学脚本。"""
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


PATCH = load_module("patch_tensor_test", "程序/相似块张量/patch_tensor.py")
HANKEL = load_module("hankel_test", "程序/汉克尔提升/hankel_lifting.py")
TUCKER = load_module("hankel_tucker_test", "程序/汉克尔塔克分解/hankel_tucker.py")
CP = load_module("hankel_cp_test", "程序/汉克尔CP分解/hankel_cp.py")
FFT = load_module("fft_test", "程序/频域与经验模态分解/fft2_decomposition.py")
BEMD = load_module("bemd_test", "程序/频域与经验模态分解/emd2_decomposition.py")
IMAGE_MAIN = load_module("image_main_test", "程序/频域与经验模态分解/main.py")
SVD = load_module("svd_test", "程序/SVD分解/svd_decomposition.py")
PCA = load_module("pca_test", "程序/PCA分解/pca_decomposition.py")


class NumericalRegressionTests(unittest.TestCase):
    def test_patch_integer_inputs_match_float_and_ties_are_stable(self):
        rng = np.random.default_rng(42)
        image8 = rng.integers(0, 256, (12, 13), dtype=np.uint8)
        image16 = image8.astype(np.uint16) * 257
        args = ((5, 5), 3, 5, 1)
        result8 = PATCH.build_patch_tensor(image8, *args)
        result8_float = PATCH.build_patch_tensor(image8.astype(np.float64), *args)
        result16 = PATCH.build_patch_tensor(image16, *args)
        result16_float = PATCH.build_patch_tensor(image16.astype(np.float64), *args)
        for actual, expected in zip(result8, result8_float):
            np.testing.assert_allclose(actual, expected)
        for actual, expected in zip(result16, result16_float):
            np.testing.assert_allclose(actual, expected)

        tied = np.ones((5, 5), dtype=np.uint8)
        _, centers, mse = PATCH.build_patch_tensor(tied, (2, 2), 3, 4, 1)
        np.testing.assert_array_equal(centers, [[1, 1], [1, 2], [1, 3], [2, 1]])
        np.testing.assert_array_equal(mse, np.zeros(4))
        with self.assertRaises(ValueError):
            PATCH.build_patch_tensor(np.array([[np.nan]]), (0, 0), 1, 1, 1)

    def test_high_depth_float_and_rgb_loading(self):
        loaders = [PATCH.load_grayscale, HANKEL.load_grayscale, IMAGE_MAIN.load_grayscale]
        loaders += [lambda path: SVD.load_grayscale(path), lambda path: PCA.load_grayscale(path)]
        loaders += [lambda path: TUCKER.load_image(path, 0), lambda path: CP.load_image(path, 0)]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            image16 = np.array([[0, 128, 255], [256, 1000, 65535]], dtype=np.uint16)
            path16 = folder / "depth16.png"
            Image.fromarray(image16).save(path16)
            for loader in loaders:
                np.testing.assert_array_equal(loader(path16), image16.astype(np.float64))

            floating = np.linspace(-2.5, 70000.25, 24 * 32, dtype=np.float32).reshape(24, 32)
            float_path = folder / "floating.tiff"
            Image.fromarray(floating, mode="F").save(float_path)
            for loader in loaders:
                np.testing.assert_allclose(loader(float_path), floating.astype(np.float64))

            resized = SVD.load_grayscale(path16, 0)
            self.assertEqual(float(resized.max()), 65535.0)
            large16 = np.tile(image16, (8, 11))
            large_path = folder / "large16.png"
            Image.fromarray(large16).save(large_path)
            reduced = SVD.load_grayscale(large_path, 16)
            self.assertGreater(float(reduced.max()), 255.0)

            rgb = np.array([[[100, 50, 0], [0, 100, 50]]], dtype=np.uint8)
            rgb_path = folder / "rgb.png"
            Image.fromarray(rgb, mode="RGB").save(rgb_path)
            expected = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            for loader in loaders:
                np.testing.assert_allclose(loader(rgb_path), expected)

    def test_bemd_truncation_is_explicit(self):
        rng = np.random.default_rng(7)
        image = rng.normal(size=(24, 25)) + 10.0
        result = BEMD.decompose_bemd(
            image, max_imfs=1, max_siftings=1, stop_threshold=1e-12
        )
        self.assertEqual(len(result["bimfs"]), 1)
        diagnostic = result["candidate_diagnostics"][0]
        self.assertFalse(diagnostic["converged"])
        self.assertEqual(diagnostic["stop_reason"], "max_siftings_reached")
        self.assertIsNotNone(diagnostic["final_relative_change"])
        self.assertIsNotNone(diagnostic["final_envelope_mean_relative_norm"])
        self.assertLess(result["rmse"], 1e-12)
        feature = BEMD.derive_bemd_features(image, result, feature_imfs=[1])
        np.testing.assert_allclose(
            feature["background"] + result["bimfs"][0], image, atol=1e-12
        )
        self.assertTrue(np.all(feature["feature_score"] >= 0.0))
        illustrative = np.full((3, 4), 6.0)
        separated = BEMD.derive_bemd_features(
            illustrative,
            {"bimfs": [np.ones((3, 4)), np.full((3, 4), 2.0)], "residual": np.full((3, 4), 3.0)},
            feature_imfs=[1],
        )
        np.testing.assert_array_equal(separated["background"], np.full((3, 4), 5.0))
        np.testing.assert_array_equal(separated["background"] + separated["detail"], illustrative)

    def test_preview_ranges_and_constant_images(self):
        constant = np.full((6, 7), 12.0)
        for module in (FFT, BEMD, SVD, PCA):
            value_range = module._display_range(constant)
            preview = module._normalize_preview(constant, value_range=value_range) if module in (FFT, BEMD) else module._preview(constant, value_range=value_range)
            self.assertGreater(int(preview.max()), 0)

        with tempfile.TemporaryDirectory() as temporary:
            result = FFT.decompose_fft2(constant)
            figure = FFT.save_fft2_results(constant, result, temporary)
            self.assertEqual(figure.axes[0].images[0].get_clim(), figure.axes[5].images[0].get_clim())
            saved = np.asarray(Image.open(Path(temporary) / "original.png"))
            self.assertGreater(int(saved.max()), 0)
            self.assertFalse((Path(temporary) / "enhanced.png").exists())

    def test_math_invariants_and_hankel_mapping(self):
        rng = np.random.default_rng(7)
        image = rng.normal(size=(17, 19))
        fft = FFT.decompose_fft2(image)
        np.testing.assert_allclose(fft["reconstruction"], image, atol=1e-12)
        np.testing.assert_allclose(
            fft["masks"]["low"] + fft["masks"]["mid"] + fft["masks"]["high"],
            np.ones_like(image),
            atol=1e-12,
        )
        np.testing.assert_allclose(fft["background"] + fft["detail"], image, atol=1e-12)

        u, singular_values, vt = SVD.compute_svd(image)
        np.testing.assert_allclose(SVD.reconstruct(u, singular_values, vt, 17), image, atol=1e-12)
        errors = [np.linalg.norm(SVD.reconstruct(u, singular_values, vt, k) - image) for k in (1, 3, 8, 17)]
        self.assertTrue(all(left >= right for left, right in zip(errors, errors[1:])))
        svd_feature = SVD.derive_feature_outputs(image, u, singular_values, vt, 3)
        np.testing.assert_allclose(
            svd_feature["background"] + svd_feature["detail"], image, atol=1e-12
        )

        pca = PCA.compute_pca(image)
        np.testing.assert_allclose(PCA.reconstruct(pca, 17), image, atol=1e-12)
        covariance_values = np.linalg.eigvalsh(np.cov(image, rowvar=False))[::-1]
        np.testing.assert_allclose(pca["explained_variance"], covariance_values[:17], atol=1e-12)
        pca_feature = PCA.derive_feature_outputs(image, pca, 3)
        np.testing.assert_allclose(
            pca_feature["background"] + pca_feature["detail"], image, atol=1e-12
        )

        patch_tensor, _, _ = PATCH.build_patch_tensor(image, (8, 9), 3, 5, 2)
        full_hosvd = PATCH.hosvd_decompose(patch_tensor, patch_tensor.shape)
        np.testing.assert_allclose(full_hosvd["reconstruction"], patch_tensor, atol=1e-12)
        np.testing.assert_allclose(
            full_hosvd["reconstruction"] + full_hosvd["residual"],
            patch_tensor,
            atol=1e-12,
        )

        lifted, positions = HANKEL.hankel_lift(image, 3, 4, 2)
        for column, (top, left) in enumerate(positions):
            np.testing.assert_array_equal(lifted[:, column], image[top : top + 3, left : left + 4].ravel())
        inverse, counts = HANKEL.inverse_hankel(lifted, positions, image.shape, (3, 4))
        np.testing.assert_allclose(inverse[counts > 0], image[counts > 0], atol=1e-12)
        hankel_full = HANKEL.low_rank_hankel(lifted, rank=min(lifted.shape))
        np.testing.assert_allclose(hankel_full["matrix"], lifted, atol=1e-12)

    def test_hankel_tensor_roundtrip_and_decompositions(self):
        image = np.arange(9 * 11, dtype=np.float64).reshape(9, 11) / 100.0
        tensor, positions = TUCKER.lift_image_tensor(image, 3, 2, 2)
        np.testing.assert_array_equal(tensor[:, :, 0, 0], image[:3, :2])
        inverse, counts = TUCKER.inverse_image_tensor(tensor, positions, image.shape)
        np.testing.assert_allclose(inverse[counts > 0], image[counts > 0], atol=1e-12)

        full = TUCKER.hosvd(tensor, tensor.shape)
        np.testing.assert_allclose(full["approximation"], tensor, atol=1e-12)
        with self.assertRaises(ValueError):
            TUCKER.hosvd(tensor, (0, 2, 2, 2))

        factors = [np.arange(1, size + 1, dtype=float).reshape(-1, 1) for size in (3, 4, 5, 6)]
        exact = CP.reconstruct_cp(factors)
        decomposition = CP.cp_als(exact, rank=1, max_iter=30, tolerance=1e-8)
        self.assertLess(decomposition["relative_errors"][-1], 1e-5)
        saved_factors = [factor.copy() for factor in decomposition["factors"]]
        saved_factors[0] *= decomposition["weights"]
        np.testing.assert_allclose(CP.reconstruct_cp(saved_factors), exact, rtol=1e-5)
        with self.assertRaises(ValueError):
            CP.cp_als(exact, rank=0)


class CliIsolationTests(unittest.TestCase):
    def run_cli(self, arguments: list[str]) -> None:
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        subprocess.run(
            [sys.executable, *arguments],
            cwd=ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_all_seven_clis_create_fresh_run_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            image_path = folder / "input.png"
            values = (np.arange(24 * 24).reshape(24, 24) % 251).astype(np.uint8)
            Image.fromarray(values).save(image_path)
            cases = [
                ("fft", ["程序/频域与经验模态分解/main.py", str(image_path), "--method", "fft", "--no-show"]),
                ("svd", ["程序/SVD分解/svd_decomposition.py", str(image_path), "--modes", "3", "--k-values", "1", "--no-show"]),
                ("pca", ["程序/PCA分解/pca_decomposition.py", str(image_path), "--modes", "3", "--k-values", "1", "--no-show"]),
                ("patch", ["程序/相似块张量/patch_tensor.py", str(image_path), "--size", "3", "--top-k", "2", "--no-show"]),
                ("hankel", ["程序/汉克尔提升/hankel_lifting.py", str(image_path), "--patch-height", "3", "--patch-width", "4", "--no-show"]),
                ("hankel_tucker", ["程序/汉克尔塔克分解/hankel_tucker.py", str(image_path), "--patch-height", "3", "--patch-width", "4", "--no-show"]),
                ("hankel_cp", ["程序/汉克尔CP分解/hankel_cp.py", str(image_path), "--patch-height", "3", "--patch-width", "4", "--no-show"]),
            ]
            for name, command in cases:
                base = folder / name
                first = [*command, "--output-dir", str(base)]
                second = first.copy()
                if name in ("svd", "pca"):
                    second[second.index("3")] = "1"
                self.run_cli(first)
                self.run_cli(second)
                runs = sorted(path for path in base.iterdir() if path.is_dir())
                self.assertEqual(len(runs), 2, name)
                summaries = list(runs[-1].rglob("summary.json"))
                self.assertEqual(len(summaries), 1, name)
                summary = json.loads(summaries[0].read_text(encoding="utf-8"))
                self.assertEqual(Path(summary["run_directory"]), runs[-1].resolve())
                if name in ("svd", "pca"):
                    self.assertFalse((runs[-1] / "mode_2.npy").exists())
                self.assertEqual(len(list(runs[-1].rglob("ppt_overview.png"))), 1, name)
                self.assertEqual(len(list(runs[-1].rglob("feature_score.npy"))), 1, name)


if __name__ == "__main__":
    unittest.main()
