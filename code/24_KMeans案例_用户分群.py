"""
案例:
    基于用户的 年收入 和 消费指数 , 根据用户的 相似性 进行 聚类
"""
import os

from docutils.nodes import label

os.environ['OMP_NUM_THREADS'] = '1'         # 设置OMP程序运行时使用的线程数

# 导包
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import calinski_harabasz_score, silhouette_score
import pandas as pd

# 1.定义函数,寻找聚类的 质心数(k值)
def dm01_find_k():
    # 1.读取数据
    df = pd.read_csv('./data/customers.csv')
    # df.info()
    # print(df.head())

    # 2.定义 sse_list,sc_list,记录:不同k值的评估效果
    sse_list = []       # sse:只考虑 簇内 ,越小越好
    sc_list = []        # sc:考虑 簇内和簇间,越大越好

    # 3.抽取特征数据
    x = df.iloc[:,3:5]
    print(x)

    # 4.定义for循环,测试不同k值的 效果
    for k in range(2,20):
        # 4.1创建(KMeans模型)对象
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=23)
        # 4.2模型训练
        estimator.fit(x)
        # 4.3模型预测
        y_pred = estimator.predict(x)
        # 4.4分别把评分添加到对应的列表中
        sse_list.append(estimator.inertia_)
        sc_list.append(silhouette_score(x, y_pred))

    # 5.绘制折线图,看看哪个 k值最小
    plt.figure(figsize=(20,10))
    plt.plot(range(2,20),sse_list,label='SSE')
    plt.show()

    plt.figure(figsize=(20, 10))
    plt.plot(range(2,20),sc_list,label='SC')
    plt.show()
    # print(sse_list)
    # print(sc_list)

# 2.定义函数,实现:模型训练,模型预测,模型评估
def dm02_train_predict():
    # 1.加载数据集
    df = pd.read_csv('./data/customers.csv')
    # 2.提取特征
    x = df.iloc[:,3:5]
    print(x)
    # 3.模型训练    k=5是刚才通过 sse+肘部法,sc轮廓系数 获取出来的
    estimator = KMeans(n_clusters=5,max_iter=100,random_state=23)
    estimator.fit(x)
    # 4.模型预测
    y_pred = estimator.predict(x)
    # print(y_pred)       # [2 1 2 1 2 1 2 1 2 1 2 1]
    # print(x.values)         # [[15,39],[15,81]]
    # 5.绘制 5个簇的 样本点 → 散点图
    plt.scatter(x.values[y_pred == 0,0],x.values[y_pred == 0,1],label='0')
    plt.scatter(x.values[y_pred == 1,0],x.values[y_pred == 1,1],label='1')
    plt.scatter(x.values[y_pred == 2,0],x.values[y_pred == 2,1],label='2')
    plt.scatter(x.values[y_pred == 3,0],x.values[y_pred == 3,1],label='3')
    plt.scatter(x.values[y_pred == 4,0],x.values[y_pred == 4,1],label='4')
    # 6.绘制 5个簇的 样本点 → 散点图
    # print(estimator.cluster_centers_)       # 5个质心的坐标
    plt.scatter(estimator.cluster_centers_[:,0],estimator.cluster_centers_[:,1],label='center')

    # 7.设置标题,x轴,y轴标签
    plt.title('Cluster of Customers')
    plt.xlabel('Annual Income(k$)')
    plt.ylabel('Spending Score(k$)')
    plt.legend()
    plt.show()


# 3.测试
if __name__ == '__main__':
    # dm01_find_k()
    dm02_train_predict()