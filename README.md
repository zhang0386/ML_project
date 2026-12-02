[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-算法实现-orange)](https://scikit-learn.org/)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-大文件存储-informational)](https://git-lfs.com/)
[![Status](https://img.shields.io/badge/状态-持续更新中-green)]()

# 机器学习学习笔记与代码

个人机器学习学习仓库，包含算法实现代码、学习笔记、数据集与训练好的模型。
覆盖从 KNN 到 XGBoost 的主流监督学习算法，以及 KMeans 聚类、时序预测、电力负荷预测等实战内容。

## 目录

- [机器学习学习笔记与代码](#机器学习学习笔记与代码)
  - [目录](#目录)
  - [目录结构](#目录结构)
  - [算法学习路径](#算法学习路径)
    - [一、KNN 近邻算法](#一knn-近邻算法)
    - [二、线性回归](#二线性回归)
    - [三、逻辑回归](#三逻辑回归)
    - [四、决策树与 CART](#四决策树与-cart)
    - [五、集成学习](#五集成学习)
    - [六、朴素贝叶斯](#六朴素贝叶斯)
    - [七、KMeans 聚类](#七kmeans-聚类)
  - [数据集说明](#数据集说明)
  - [模型文件](#模型文件)
  - [实战项目：load\_predict\_project](#实战项目load_predict_project)
  - [运行环境](#运行环境)
  - [克隆说明](#克隆说明)
  - [学习建议](#学习建议)

---

## 目录结构

```
ML_project/
├── code/                   # 算法实现代码（24 个脚本 + 1 个 Notebook）
├── note_pdf/               # 学习笔记（9 份 PDF）
├── data/
│   ├── databases_csv/      # 13 个 CSV 数据集
│   ├── data_png/           # 图像数据（手写数字、决策树可视化）
│   └── data_txt/           # 文本数据（中文停用词）
├── model/                  # 训练好的模型（.pkl）
├── load_predict_project/   # 电力负荷预测实战项目
├── .gitattributes          # Git LFS 跟踪配置
├── .gitignore
└── README.md

```

---

## 算法学习路径

### 一、KNN 近邻算法

| 序号 | 代码文件 | 内容说明 | 对应笔记 |
|:---:|:---|:---|:---|
| 01 | `01_KNN算法_分类思路.py` | KNN 分类基本思路与流程 | KNN算法.pdf |
| 02 | `02_KNN算法_回归思路.py` | KNN 回归思路（平均法） | KNN算法.pdf |
| 03 | `03_特征预处理_归一化操作.py` | Min-Max 归一化 | KNN算法.pdf |
| 04 | `04_特征预处理_标准化操作.py` | Z-Score 标准化 | KNN算法.pdf |
| 05 | `05_KNN算法_鸢尾花案例.py` | 鸢尾花分类完整案例 | KNN算法.pdf |
| 06 | `06_网格搜索和交叉验证.py` | GridSearchCV 超参数调优 | KNN算法.pdf |
| 07 | `07_手写数字识别案例.py` | KNN 实战：手写数字识别 | KNN算法.pdf |

### 二、线性回归

| 序号 | 代码文件 | 内容说明 | 对应笔记 |
|:---:|:---|:---|:---|
| 08 | `08_线性回归API入门.py` | LinearRegression 基本用法 | 线性回归.pdf |
| 09 | `09_波士顿房价预测_正规方程法.py` | 正规方程法求解线性回归 | 线性回归.pdf |
| 10 | `10_波士顿房价预测_随机梯度下降法.py` | SGD 随机梯度下降求解 | 线性回归.pdf |
| 11 | `11_L1和L2正则化解决过拟合问题.py` | Ridge / Lasso 正则化 | 线性回归.pdf |

### 三、逻辑回归

| 序号 | 代码文件 | 内容说明 | 对应笔记 |
|:---:|:---|:---|:---|
| 12 | `12_逻辑回归_癌症预测.py` | 癌症二分类预测 | 逻辑回归.pdf |
| 13 | `13_混淆矩阵_精确率_召回率_召回率_F1.py` | 分类评估指标体系 | 逻辑回归.pdf |

### 四、决策树与 CART

| 序号 | 代码文件 | 内容说明 | 对应笔记 |
|:---:|:---|:---|:---|
| 14 | `14_电信客户流失案例.py` | 电信客户流失分类分析 | 决策树.pdf |
| 15 | `15_泰坦尼克号案例_CART树分类.py` | CART 分类树实战 | 决策树.pdf |
| 16 | `16_线性回归和回归决策树对比.py` | 回归模型效果对比 | 决策树.pdf |

### 五、集成学习

| 序号 | 代码文件 | 内容说明 | 对应笔记 |
|:---:|:---|:---|:---|
| 17 | `17_随机森林算法.py` | 随机森林分类与回归 | 集成学习.pdf |
| 18 | `18_AdaBoost算法_葡萄酒识别.py` | AdaBoost 提升法 | 集成学习.pdf |
| 19 | `19_GBDT_泰坦尼克号案例.py` | 梯度提升决策树 | 集成学习.pdf |
| 20 | `20_xgboost_红酒品质分类案例.py` | XGBoost 实战 | 集成学习.pdf |

### 六、朴素贝叶斯

| 序号 | 代码文件 | 内容说明 | 对应笔记 |
|:---:|:---|:---|:---|
| 21 | `21_朴素贝叶斯_商品评论情感分析.py` | 文本情感分类 | 朴素贝叶斯.pdf |

### 七、KMeans 聚类

| 序号 | 代码文件 | 内容说明 | 对应笔记 |
|:---:|:---|:---|:---|
| 22 | `22_Kmeans聚类API_入门.py` | KMeans 基本用法 | 聚类.pdf |
| 23 | `23_聚类算法评估指标演示.py` | 轮廓系数等评估指标 | 聚类.pdf |
| 24 | `24_KMeans案例_用户分群.py` | 用户分群实战 | 聚类.pdf |


> **说明**：`code/` 下共 24 个 Python 脚本 + 1 个 Notebook，编号 01–24 连续无重复。
> 笔记 `note_pdf/` 共 9 份，与上述章节一一对应。

## 数据集说明

所有 CSV 数据集位于 `data/databases_csv/` 目录下。

| 数据集 | 文件名 | 主要用途 |
|:---|:---|:---|
| 泰坦尼克 | `titanic_train.csv`<br>`titanic_test.csv` | CART分类树、GBDT案例 |
| 乳腺癌 | `breast-cancer-wisconsin.csv`<br>`breast-cancer-with-header.csv` | 逻辑回归癌症预测 |
| 电信客户流失 | `churn.csv`<br>`churn_nom.csv` | 决策树客户流失分析 |
| 红酒品质 | `winequality-red.csv` | XGBoost葡萄酒识别 |
| 葡萄酒质量 | `winequality.csv` | AdaBoost葡萄酒识别 |
| 客户数据 | `customers.csv` | KMeans用户分群 |
| 手写数字 | `手写数字识别.csv` | KNN 手写数字识别（Git LFS 存储，约 211 MB） |

其他数据：

| 类型 | 路径 | 说明 |
|:---|:---|:---|
| 中文停用词 | `data/data_txt/stopwords.txt` | 文本预处理 |
| 演示图像 | `data/data_png/demo.png` | 图像读取演示 |
| 决策树可视化 | `data/data_png/titanic_tree.png` | 泰坦尼克决策树结构图 |

---

## 模型文件

| 模型 | 文件 | 大小 | 存储方式 |
|:---|:---|:---|:---|
| 手写数字识别 | `model/手写数字识别.pkl` | 约 211 MB | Git LFS |
| 红酒品质分类 | `model/红酒品质分类.pkl` | 约 986 KB | 普通存储 |

---

## 实战项目：load_predict_project

电力负荷预测项目，独立子工程，结构如下：

```
load_predict_project/
├── README.md
├── data/       # 训练与测试数据
├── fig/        # 可视化结果（真实负荷与预测对比图）
├── model/      # XGBoost 训练模型（.pkl）
├── src/        # 核心代码（train.py / predict.py）
└── utils/      # 工具函数（log.py / common.py）

```

运行流程：

```bash
cd load_predict_project
python src/train.py       # 训练模型，输出 .pkl 到 model/
python src/predict.py     # 加载模型预测，结果图输出到 fig/

```

---

## 运行环境

- Python 3.x
- 主要依赖：`numpy`、`pandas`、`scikit-learn`、`matplotlib`、`xgboost`、`joblib`

安装依赖：

```bash
pip install -r requirements.txt

```

若未使用 requirements.txt，可手动安装：

```bash
pip install numpy pandas scikit-learn matplotlib xgboost joblib

```

---

## 克隆说明

本仓库使用 Git LFS 存储大文件，克隆前请先安装 [Git LFS](https://git-lfs.com)，否则 `model/手写数字识别.pkl` 只会下载到一个几百字节的指针文件而非真实模型。

```bash
git lfs install
git clone https://github.com/zhang0386/ML_project.git

```

已克隆的用户补充拉取 LFS 文件：

```bash
git lfs pull

```

---

## 学习建议

1. **按编号顺序阅读**：`code/` 中脚本按学习顺序编号，从 01 到 24 循序渐进。
2. **代码与笔记配合**：每个脚本右侧标注了对应笔记，遇到不理解的概念可查阅 PDF。
3. **注意路径修改**：部分脚本中的数据集路径为本地绝对路径（如 `F:/ML_project/data/...`），换机器运行前请改为相对路径或实际路径。
4. **模型加载方式**：`.pkl` 文件使用 `joblib` 或 `pickle` 加载：

   ```python
   import joblib
   model = joblib.load("model/红酒品质分类.pkl")

   ```