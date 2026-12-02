"""
线性回归介绍(linear Regressor):
    概述/目的:
        用线性公式 来描述 多个自变量(特征) 和 1个因变量(标签)之间 关系的,对其关系进行建模,基于特征 预测 标签
        线性回归属于:有监督学习,即:有特征,有标签,且标签连续
    分类:
        一元线性回归: 1个特征列 + 1个标签列
        多元线性回归: 多个特征列 + 1个标签列
    公式:
        一元线性回归:
            y = kx + b → wx + b
                k:数学中叫斜率,在机器学习中叫Weight(权重),简称: w
                b:数学中叫截距,机器学习中叫Bias(偏置),简称: b
        多元线性回归:
            y = w1x1 + w2x2 + w3x3 +wnxn + b
                = w的转置 * x + b

    误差 = 预测值 - 真实值
    损失函数(Loss Function,也叫成本函数,代价函数,目标函数,Cost Function):
        用于描述 每个样本点 和 预测值之间关系,让损失函数最小,就是让 误差和小,线性回归效率,评估就越高
    问题:如何让损失函数最小
    答案:
        思路1: 正规方程法
        思路2: 梯度下降法

    损失函数分类:
        最小二乘: 每个样本点误差的平方和
        MSE(Mean Square Error,均方误差):每个样本点误差的平方和 / 样本总数
        RMSE(Root Mean Square Error,均方根误差):均方误差 开平方根
        MAE(Mean Absolute Error,平均绝对误差):每个样本点误差的绝对值和 / 样本总数

矩阵相关:
    1范数 = 向量中各元素 绝对值 之和
    2范数 = 向量的模长 , 即: 各个元素平方和,开平方根
"""
from scipy.linalg import pinvh
# 导包
from sklearn.linear_model import LinearRegression

# 案例:演示线性回归API入门
# 1.准备数据
x_train =[[160],[166],[172],[174],[180]]
y_train = [56.3,60.6,65.1,68.5,75]
x_test = [[176]]

# 2.数据预处理,这里不需要
# 3.特征工程(特征提取,特征预处理),这里不需要

# 4.模型训练
# 4.1创建模型对象
estimator = LinearRegression()
# 4.2具体的训练动作
estimator.fit(x_train, y_train)
# 4.3打印参数,w,b
print(f'权重:{estimator.coef_}')
print(f'偏置:{estimator.intercept_}')

# 5.模型预测
y_pred = estimator.predict(x_test)
print(f'预测值:{y_pred}')
# 6.模型评估