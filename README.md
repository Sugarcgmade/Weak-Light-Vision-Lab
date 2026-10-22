# 弱光图像分解

把图片放入“输入图片”，运行一种方法，到“输出”查看分量和重构图。

```text
输入图片/    待处理原图
程序/        每种分解方法一个目录
输出/        每次运行的新结果
AGENTS.md    AI 工作约定
README.md   使用说明
```

从项目根目录运行。环境需要 Python 3.10+、numpy、scipy、matplotlib、pillow。

## 小波分解

```powershell
python 程序/小波分解/main.py 输入图片/complex_noise.png
```

默认四层 B3 样条分解，D1 权重为0.5，其余权重为1。
改变分解核，同时保持 D1 减半：

```powershell
python 程序/小波分解/main.py 输入图片/complex_noise.png --order 7 --d1-weight 0.5
```

`--order` 可选1、3、5、7、9；`--levels` 可选1～10；`--d1-weight 1` 表示完整重构。
先看结果中的“对比图.png”。各分量使用相同对称色标；原图和重构使用相同原图灰度范围。
“实际系数.npz”保存原图、分量和重构的实际数值。“参数.json”保存运行参数。
改变分解核会改变系数矩阵。保持相同权重，不表示保持相同系数矩阵。

## 其他方法

| 方法 | 命令入口 |
|---|---|
| SVD | `python 程序/SVD分解/svd_decomposition.py 输入图片/test.png --no-show` |
| PCA | `python 程序/PCA分解/pca_decomposition.py 输入图片/test.png --no-show` |
| 低秩与稀疏 | `python 程序/低秩与稀疏分解/main.py 输入图片/complex_noise.png --epsilon 1000 --max-side 32` |
| FFT / BEMD | `python 程序/频域与经验模态分解/main.py 输入图片/test.png --emd-max-side 64 --no-show` |
| Patch Tensor | `python 程序/相似块张量/patch_tensor.py 输入图片/test.png --stride 4 --no-show` |
| Hankel → SVD | `python 程序/汉克尔提升/hankel_lifting.py 输入图片/test.png --stride 4 --no-show` |
| Hankel → Tucker | `python 程序/汉克尔塔克分解/hankel_tucker.py 输入图片/ordinary_noise.png --no-show` |
| Hankel → CP | `python 程序/汉克尔CP分解/hankel_cp.py 输入图片/ordinary_noise.png --no-show` |

各入口加 `--help` 查看参数。旧方法先看 `ppt_overview.png`，具体输出保持原算法格式。
SVD 的 `--modes` 指定保存的秩一分量数量；不是自动识别光斑。
低秩与稀疏的 epsilon 是剩余噪声矩阵的 Frobenius 范数上限，1000仅为运行示例；根据噪声、尺寸和灰度范围设定。
该方法输出 L、S、N，重构结果为 L+S。收敛状态在参数文件中。
所有方法支持 `--output-dir` 指定基目录，每次生成唯一“运行_*”子目录。

## 数值与数据

NPY/NPZ 保存 float64 源灰度；PNG 仅用于预览，不能用独立归一化的预览计算亮度变化。
RGB 灰度权重为0.299R+0.587G+0.114B。坐标为从0开始的(row,column)。
`complex_noise.png`来自桌面原图；`test.png`无随附真值；clean和ordinary_noise为此前演示样本，不视为正式标注。
上游生成器独立维护。本项目只读图、分解和保存结果。
分量可能混合光斑、背景和噪声；图像变平滑不等于检测性能提升。

## 维护

检查代码：`python -m unittest 程序.检查.test_regressions -v`。
语法检查：`python -m compileall -q 程序`。差异检查：`git diff --check`。
“程序/检查”只供维护，不参与日常操作。

2026-10-22 之前的目录、文档与历史结果完整归档于同级目录：
`../Weak-Light-Vision-Lab_归档_20261022_151705/`。
原方法代码已迁入“程序”；旧网页和汇报脚本保留在归档中。
Git和工具配置继续保留，不属于实验流程。
