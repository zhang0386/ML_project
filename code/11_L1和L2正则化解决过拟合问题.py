"""
案例:
    演示 欠拟合,正好拟合 ,过拟合,L1正则化 ,L2正则化
回顾:
    欠拟合:    模型在训练集和测试集表现效果都不好
    正好拟合:    模型在训练集和测试集表现效果都好
    过拟合:    模型在训练集表现效果好,在测试集表现不好

过拟合,欠拟合解释:
    产生原因:
        欠拟合:模型简单
        过拟合:模型复杂
    解决方案:
        欠拟合:增加特征,从而增加 模型复杂度
        过拟合:减小模型复杂度,手动筛选(减少)特征列,L1和L2正则化

L1和L2正则化介绍:
    目的/思路:
        都是基于 惩罚系数 来修改(特征列的) 权重的,惩罚系数越大,则修改力度就越大,对应的权重就越小
    区别:
        L1正则化，可以实现让权重变为0，从而达到 特征选择的目的
        L2正则化,只能让权重无限趋近于0，但不能为0
"""

# 导包
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split    # 数据集划分
from sklearn.linear_model import LinearRegression   # 正规方程的回归模型
from sklearn.metrics import mean_squared_error ,root_mean_squared_error, mean_absolute_error
from sklearn.linear_model import Lasso , Ridge

# 1.定义函数,模拟:欠拟合
def dm01_under_fitting():
    # 1.准备数据
    # 1.1指定随机种子,则每次生成(噪声)的数据都是固定的
    np.random.seed(23)
    # 1.2随机生成x轴 100个数据 模拟:特征
    x = np.random.uniform(-3,3,100) # 参1:最小值 参2:最大值 参3:生成的个数
    # 1.3基于x轴值,通过线性公式,生成y轴100个数据,模拟:标签
    # 线性公式:y = kx + b = 0.5 * x ** 2 + x + 噪声
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0,1,100)    # 参1:均值 参2:标准差 参3:生成个数
    # 1.4查看生成的特征和标签
    # print(f'特征(x):{x}')
    # print(f'标签(y):{y}')

    # 2.数据预处理,把x轴(特征)转成 多行1列的形式
    X = x.reshape(-1,1)
    print(f'处理后的特征:{X}')

    # 3.特征工程,这里不做,直接用100条数据,先训练,后预测

    # 4.模型训练
    # 4.1创建模型对象
    estimator = LinearRegression()
    # 4.2训练模型
    estimator.fit(X,y)

    # 5.模型预测
    y_pred = estimator.predict(X)

    # 6.模型评估
    print(f'均方误差:{mean_squared_error(y,y_pred)}')

    # 7.绘图
    plt.scatter(x,y)        #  以散点图的形式绘制 真实值
    plt.plot(x,y_pred,color='red')      # 以线图的形式绘制 预测值
    plt.show()

# 2.定义函数,模拟:正好拟合
def dm02_just_fitting():
    # 1.准备数据
    # 1.1指定随机种子,则每次生成(噪声)的数据都是固定的
    np.random.seed(23)
    # 1.2随机生成x轴 100个数据 模拟:特征
    x = np.random.uniform(-3,3,100) # 参1:最小值 参2:最大值 参3:生成的个数
    # 1.3基于x轴值,通过线性公式,生成y轴100个数据,模拟:标签
    # 线性公式:y = kx + b = 0.5 * x ** 2 + x + 噪声
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0,1,100)    # 参1:均值 参2:标准差 参3:生成个数
    # 1.4查看生成的特征和标签
    # print(f'特征(x):{x}')
    # print(f'标签(y):{y}')

    # 2.数据预处理,把x轴(特征)转成 多行1列的形式
    # 2.1把上述的x轴(特征)转成 多行1列的形式,即:[[1],[2],[3],[4],[5]]
    X = x.reshape(-1,1)
    print(f'处理后的特征:{X}')

    # 2.2因为目前特征列只有1列,模型过于简单,会出现欠拟合的问题,我们新增1列 特征列 从而增加模型的复杂度
    # 即:[[1,1],[2,4],[3,9],[4,16],[5,25]]
    X2 = np.hstack([X,X**2]) # 该函数作用: 横向拼接,即:拼接两个数组,拼接后数组的行数不变,拼接后数组的列数等于拼接前数组的列数之和
    print(f'处理后的特征:{X2[:5]}')

    # 3.特征工程,这里不做,直接用100条数据,先训练,后预测

    # 4.模型训练
    # 4.1创建模型对象
    estimator = LinearRegression()
    # 4.2训练模型
    estimator.fit(X2,y)

    # 5.模型预测
    y_pred = estimator.predict(X2)

    # 6.模型评估
    print(f'均方误差:{mean_squared_error(y,y_pred)}')

    # 7.绘图
    plt.scatter(x,y)        #  以散点图的形式绘制 真实值
    # np.sort(x):对x轴(特征)排序,默认是:升序
    # np.argsort(x):对x轴(特征)排序,返回排序后的索引
    # 例如:   排序前x轴是 [11,33,22]  → 对应索引:[0,1,2]
    # 排序后 : x轴是     [11,22,33]  → 对应索引:[0,2,1]
    plt.plot(np.sort(x),y_pred[np.argsort(x)],color='red')      # 以线图的形式绘制 预测值
    plt.show()

# 3.定义函数，模拟:过拟合
def dm03_over_fitting():
    # 1.准备数据
    # 1.1指定随机种子,则每次生成(噪声)的数据都是固定的
    np.random.seed(23)
    # 1.2随机生成x轴 100个数据 模拟:特征
    x = np.random.uniform(-3,3,100) # 参1:最小值 参2:最大值 参3:生成的个数
    # 1.3基于x轴值,通过线性公式,生成y轴100个数据,模拟:标签
    # 线性公式:y = kx + b = 0.5 * x ** 2 + x + 噪声
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0,1,100)    # 参1:均值 参2:标准差 参3:生成个数
    # 1.4查看生成的特征和标签
    # print(f'特征(x):{x}')
    # print(f'标签(y):{y}')

    # 2.数据预处理,把x轴(特征)转成 多行1列的形式
    # 2.1把上述的x轴(特征)转成 多行1列的形式,即:[[1],[2],[3],[4],[5]]
    X = x.reshape(-1,1)
    print(f'处理后的特征:{X[:5]}')

    # 2.2因为目前特征列只有1列,模型过于简单,会出现欠拟合的问题,我们新增9列 特征列 从而增加模型的复杂度
    # 即:[[1,1**2,1**3,1**4,1**5...],[2...],[3...]...]
    # 该函数作用: 横向拼接,即:拼接两个数组,拼接后数组的行数不变,拼接后数组的列数等于拼接前数组的列数之和
    X3 = np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])
    print(f'处理后的特征:{X3[:5]}')

    # 3.特征工程,这里不做,直接用100条数据,先训练,后预测

    # 4.模型训练
    # 4.1创建模型对象
    estimator = LinearRegression()
    # 4.2训练模型
    estimator.fit(X3,y)

    # 5.模型预测
    y_pred = estimator.predict(X3)

    # 6.模型评估
    print(f'均方误差:{mean_squared_error(y,y_pred)}')

    # 7.绘图
    plt.scatter(x,y)        #  以散点图的形式绘制 真实值
    # np.sort(x):对x轴(特征)排序,默认是:升序
    # np.argsort(x):对x轴(特征)排序,返回排序后的索引
    # 例如:   排序前x轴是 [11,33,22]  → 对应索引:[0,1,2]
    # 排序后 : x轴是     [11,22,33]  → 对应索引:[0,2,1]
    plt.plot(np.sort(x),y_pred[np.argsort(x)],color='red')      # 以线图的形式绘制 预测值
    plt.show()

# 4.定义函数,模拟:L1正则化
def dm04_l1_regularization():
    # 1.准备数据
    # 1.1指定随机种子,则每次生成(噪声)的数据都是固定的
    np.random.seed(23)
    # 1.2随机生成x轴 100个数据 模拟:特征
    x = np.random.uniform(-3,3,100) # 参1:最小值 参2:最大值 参3:生成的个数
    # 1.3基于x轴值,通过线性公式,生成y轴100个数据,模拟:标签
    # 线性公式:y = kx + b = 0.5 * x ** 2 + x + 噪声
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0,1,100)    # 参1:均值 参2:标准差 参3:生成个数
    # 1.4查看生成的特征和标签
    # print(f'特征(x):{x}')
    # print(f'标签(y):{y}')

    # 2.数据预处理,把x轴(特征)转成 多行1列的形式
    # 2.1把上述的x轴(特征)转成 多行1列的形式,即:[[1],[2],[3],[4],[5]]
    X = x.reshape(-1,1)
    print(f'处理后的特征:{X[:5]}')

    # 2.2因为目前特征列只有1列,模型过于简单,会出现欠拟合的问题,我们新增9列 特征列 从而增加模型的复杂度
    # 即:[[1,1**2,1**3,1**4,1**5...],[2...],[3...]...]
    # 该函数作用: 横向拼接,即:拼接两个数组,拼接后数组的行数不变,拼接后数组的列数等于拼接前数组的列数之和
    X3 = np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])
    print(f'处理后的特征:{X3[:5]}')

    # 3.特征工程,这里不做,直接用100条数据,先训练,后预测

    # 4.模型训练
    # 4.1创建模型对象
    # estimator = LinearRegression()      # 正规方程 线性回归模型
    # 改为创建 L1正则化对象
    estimator = Lasso(alpha=0.1)

    # 4.2训练模型
    estimator.fit(X3,y)

    # 5.模型预测
    y_pred = estimator.predict(X3)

    # 6.模型评估
    print(f'均方误差:{mean_squared_error(y,y_pred)}')

    # 7.绘图
    plt.scatter(x,y)        #  以散点图的形式绘制 真实值
    # np.sort(x):对x轴(特征)排序,默认是:升序
    # np.argsort(x):对x轴(特征)排序,返回排序后的索引
    # 例如:   排序前x轴是 [11,33,22]  → 对应索引:[0,1,2]
    # 排序后 : x轴是     [11,22,33]  → 对应索引:[0,2,1]
    plt.plot(np.sort(x),y_pred[np.argsort(x)],color='red')      # 以线图的形式绘制 预测值
    plt.show()

# 5.定义函数,模拟:L2正则化
def dm05_l2_regularization():
    # 1.准备数据
    # 1.1指定随机种子,则每次生成(噪声)的数据都是固定的
    np.random.seed(23)
    # 1.2随机生成x轴 100个数据 模拟:特征
    x = np.random.uniform(-3,3,100) # 参1:最小值 参2:最大值 参3:生成的个数
    # 1.3基于x轴值,通过线性公式,生成y轴100个数据,模拟:标签
    # 线性公式:y = kx + b = 0.5 * x ** 2 + x + 噪声
    y = 0.5 * x ** 2 + x + 2 + np.random.normal(0,1,100)    # 参1:均值 参2:标准差 参3:生成个数
    # 1.4查看生成的特征和标签
    # print(f'特征(x):{x}')
    # print(f'标签(y):{y}')

    # 2.数据预处理,把x轴(特征)转成 多行1列的形式
    # 2.1把上述的x轴(特征)转成 多行1列的形式,即:[[1],[2],[3],[4],[5]]
    X = x.reshape(-1,1)
    print(f'处理后的特征:{X[:5]}')

    # 2.2因为目前特征列只有1列,模型过于简单,会出现欠拟合的问题,我们新增9列 特征列 从而增加模型的复杂度
    # 即:[[1,1**2,1**3,1**4,1**5...],[2...],[3...]...]
    # 该函数作用: 横向拼接,即:拼接两个数组,拼接后数组的行数不变,拼接后数组的列数等于拼接前数组的列数之和
    X3 = np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])
    print(f'处理后的特征:{X3[:5]}')

    # 3.特征工程,这里不做,直接用100条数据,先训练,后预测

    # 4.模型训练
    # 4.1创建模型对象
    # estimator = LinearRegression()      # 正规方程 线性回归模型
    # 改为创建 L1正则化对象
    # estimator = Lasso(alpha=0.1)
    # 创建L2正则化对象
    estimator = Ridge(alpha=0.1)

    # 4.2训练模型
    estimator.fit(X3,y)

    # 5.模型预测
    y_pred = estimator.predict(X3)

    # 6.模型评估
    print(f'均方误差:{mean_squared_error(y,y_pred)}')

    # 7.绘图
    plt.scatter(x,y)        #  以散点图的形式绘制 真实值
    # np.sort(x):对x轴(特征)排序,默认是:升序
    # np.argsort(x):对x轴(特征)排序,返回排序后的索引
    # 例如:   排序前x轴是 [11,33,22]  → 对应索引:[0,1,2]
    # 排序后 : x轴是     [11,22,33]  → 对应索引:[0,2,1]
    plt.plot(np.sort(x),y_pred[np.argsort(x)],color='red')      # 以线图的形式绘制 预测值
    plt.show()

# 6.测试
if __name__ == '__main__':
    # dm01_under_fitting()
    # dm02_just_fitting()
    # dm03_over_fitting()
    # dm04_l1_regularization()
    dm05_l2_regularization()