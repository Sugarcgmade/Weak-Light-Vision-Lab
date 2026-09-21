# methods

本目录按方法语义组织弱光视觉研究方法。`baseline`、`matrix`、`lifting`、`tensor` 是固定的类别边界；新增单个方法时，在对应类别下按需建立 `methods/<类别>/<算法>/`，不要为单个方法重构整体分类。本次仅保留类别说明，不预建算法目录。

- `baseline/`：传统图像增强、目标检测或目标提取基线。
- `matrix/`：二维矩阵结构与低秩方法，包括 SVD、PCA、NMF。
- `lifting/`：把图像变换为 patch、Hankel 或其他高维表示的表示方法。
- `tensor/`：高阶张量方法，包括 Tucker、CP、t-SVD，以及以 TNN 为代表的张量核范数正则或优化方法。

OpenCV 是实现工具，不是独立的方法类别。未来可用 `methods/baseline/clahe/`、`methods/matrix/svd/` 作为目录命名示例，但本次不创建这些示例目录。
