# weak-light-vision-lab

`weak-light-vision-lab` 是面向科研实验的弱光视觉研究仓库。项目关注图像增强、弱光目标检测与提取、低秩矩阵方法、张量方法和高维表示，用于方法比较、指标评价与结果分析；当前阶段只建立目录与研究文档，不实现算法、不声明依赖。

## 项目边界与上下游

独立项目 `weak-light-scene-generator` 位于上游，负责生成可控弱光场景和实验数据；本项目位于下游，负责记录数据来源、组织方法实验、评价指标、可视化和生成结果。数据优先通过路径引用上游数据，按实验需要也可存放小型样本；本项目不实现数据生成器，具体数据格式待后续对接确定。

```text
weak-light-scene-generator  →  可控弱光数据
                                  ↓
                         weak-light-vision-lab
                         方法实验与结果分析
```

## 研究路线

```text
原始弱光
    → baseline
    → matrix
    → lifting
    → tensor
    → 改进
```

这是一条用于组织研究比较的路线，不表示所有实验都必须按顺序串行执行。`lifting` 是表示变换，可被矩阵方法或张量方法复用，也不要求先做矩阵分解。

## 目录结构

```text
weak-light-vision-lab/
├── README.md
├── data/README.md
├── methods/
│   ├── README.md
│   ├── baseline/README.md
│   ├── matrix/README.md
│   ├── lifting/README.md
│   └── tensor/README.md
├── experiments/README.md
├── metrics/README.md
├── visualization/README.md
└── outputs/README.md
```

方法按语义归类：`baseline` 是传统基线，`matrix` 是二维矩阵方法，`lifting` 是表示变换，`tensor` 是高阶张量方法。OpenCV 是实现工具，不单独成为方法类别。具体算法按需要建立 `methods/<类别>/<算法>/`，例如 `methods/baseline/clahe/`、`methods/matrix/svd/` 仅为未来示例，本次不创建。

`matrix` 覆盖 SVD、PCA、NMF；`tensor` 覆盖 Tucker、CP、t-SVD、TNN。TNN 是正则项或优化方法，不把它误写成一种张量分解本身。

## 研究资料约定

- `data/` 记录数据来源、版本与路径，优先引用上游数据；按实验需要可存放小型样本，但不在此实现数据生成器，格式暂不预设。
- `experiments/` 按实验课题按需建立 `<实验名>/`，保存配置、未来的运行入口和人工记录；不预建独立 `configs/` 目录。
- `metrics/` 统一指标定义；各指标的适用条件和具体定义在后续研究中明确。
- `visualization/` 统一图像、奇异值谱和曲线绘制，避免与算法类别耦合。
- `outputs/` 保存生成结果，按实验使用 `outputs/<实验名>/` 组织。

新增单个方法时只在对应类别下增加方法目录，不为单一方法重构类别边界。当前仓库仅包含目录和 README，不包含算法、依赖、package 配置或实验输出。
