# tensor

本目录用于高阶数据的张量表示、分解和结构分析。典型输入可记为 `X ∈ R^(I×J×K)`，用于研究弱光图像及其升维表示中的多维结构。

固定覆盖范围包括 Tucker、CP、t-SVD 和 TNN。Tucker、CP、t-SVD 是分解或分解框架；TNN（Tensor Nuclear Norm）是正则项或优化方法，不把 TNN 当作张量分解本身。具体算法按需建立独立目录，本次不预建这些示例目录。
