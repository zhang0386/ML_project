"""
案例:
    演示聚类算法的评估指标,即:SSE + 肘部法,SC轮廓系数法,SH轮廓系数法

聚类算法的评估指标:
    思路1:SSE + 肘部法
        SSE:
            概述:
                所有簇的 所有样本到该质心的 误差的平方和
            特点:
                随着K值的增加,SSE会逐渐减少
            目标:
                SSE值越小,代表簇内样本越聚集,内聚程度越高
        肘部法:
            K值越大,SSE值会随之减少,下降梯度陡然变缓的时候,那个K值,就是我们要的最佳值

    思路2:SC轮廓系数
        考虑簇内 → 聚集程度,越小越好
        考虑簇外 → 分离程度,越大越好

    思路3:CH轮廓系数
        考虑簇内 → 聚集程度,越小越好
        考虑簇外 → 分离程度,越大越好
        考虑K值 → K值越小,代表簇内样本越聚集,内聚程度越高

"""
import os
os.environ['OMP_NUM_THREADS'] = '1'     # 设置OMP程序运行时使用的线程数

# 导包
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score, silhouette_score


# 1.定义函数,演示:SSE + 肘部法
def dm01_sse():
    # 1.定义sse列表,记录:每个K值 SSE值
    sse_list = []

    # 2.生成数据集 参1:样本数量 参2:特征数量 参3:4个簇 参4:4个簇的std标准差 参5:固定随机种子
    x,y= make_blobs(
        n_samples=1000,
        n_features=2,
        centers=[[-1,-1],[0,0],[1,1],[2,2]],
        cluster_std=[0.4, 0.2,0.2,0.2],
        random_state=23
    )

    # 3.for训练遍历,获取每个k值,计算对应的sse值,并添加到 sse_list列表中
    for k in range(1,100):
        # 3.1创建KMeans对象 参1:簇的数量 参2:最大迭代次数 参3:固定随机种子
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=23)
        # 3.2训练模型
        estimator.fit(x)
        # 3.3模型预测
        # 3.4获取每个簇的sse值
        sse_value = estimator.inertia_
        # 3.5将每个k值对应的sse值,添加到sse_list列表中
        sse_list.append(sse_value)

    # 4.绘制SSE曲线 → 数据的可视化
    # print(sse_list)
    # 4.1创建画布,指定:画布的尺寸
    plt.figure(figsize=(20,10))
    # 4.2设置标题
    plt.title('SSE VALUE')
    # 4.3设置x轴的刻度
    plt.xticks(range(0,100,3))
    # 4.4添加x轴 y轴标签
    plt.xlabel('k')
    plt.ylabel('sse')
    # 4.5绘制网格
    plt.grid()
    # 4.6绘制折线图
    # 参1:k值 参2:k值对应的sse值
    plt.plot(range(1,100),sse_list,'r-')
    # 4.7显示图形
    plt.show()

# 2.定义函数,演示:SC轮廓系数法
def dm02_sc():
    # 1.定义sc列表,记录:每个K值 sc值
    sc_list = []

    # 2.生成数据集 参1:样本数量 参2:特征数量 参3:4个簇 参4:4个簇的std标准差 参5:固定随机种子
    x,y= make_blobs(
        n_samples=1000,
        n_features=2,
        centers=[[-1,-1],[0,0],[1,1],[2,2]],
        cluster_std=[0.4, 0.2,0.2,0.2],
        random_state=23
    )

    # 3.for训练遍历,获取每个k值,计算对应的sc值,并添加到 sc_list列表中
    for k in range(2,100):      # 考虑簇外,至少2个簇
        # 3.1创建KMeans对象 参1:簇的数量 参2:最大迭代次数 参3:固定随机种子
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=23)
        # 3.2训练模型
        estimator.fit(x)
        # 3.3模型预测
        y_pred = estimator.predict(x)
        # 3.4获取每个簇的sc值
        sc_value = silhouette_score(x,y_pred)
        # 3.5将每个k值对应的sc值,添加到sc_list列表中
        sc_list.append(sc_value)

    # 4.绘制sc曲线 → 数据的可视化
    # print(sc_list)
    # 4.1创建画布,指定:画布的尺寸
    plt.figure(figsize=(20,10))
    # 4.2设置标题
    plt.title('sc VALUE')
    # 4.3设置x轴的刻度
    plt.xticks(range(0,100,3))
    # 4.4添加x轴 y轴标签
    plt.xlabel('k')
    plt.ylabel('sc')
    # 4.5绘制网格
    plt.grid()
    # 4.6绘制折线图
    # 参1:k值 参2:k值对应的sc值
    plt.plot(range(2,100),sc_list,'r-')
    # 4.7显示图形
    plt.show()
    
# 3.定义函数,演示:CH轮廓系数法
def dm03_ch():
    # 1.定义ch列表,记录:每个K值 ch值
    ch_list = []

    # 2.生成数据集 参1:样本数量 参2:特征数量 参3:4个簇 参4:4个簇的std标准差 参5:固定随机种子
    x,y= make_blobs(
        n_samples=1000,
        n_features=2,
        centers=[[-1,-1],[0,0],[1,1],[2,2]],
        cluster_std=[0.4, 0.2,0.2,0.2],
        random_state=23
    )

    # 3.for训练遍历,获取每个k值,计算对应的ch值,并添加到 ch_list列表中
    for k in range(2,100):      # 考虑簇外,至少2个簇
        # 3.1创建KMeans对象 参1:簇的数量 参2:最大迭代次数 参3:固定随机种子
        estimator = KMeans(n_clusters=k,max_iter=100,random_state=23)
        # 3.2训练模型
        estimator.fit(x)
        # 3.3模型预测
        y_pred = estimator.predict(x)
        # 3.4获取每个簇的ch值
        ch_value = calinski_harabasz_score(x,y_pred)
        # 3.5将每个k值对应的ch值,添加到ch_list列表中
        ch_list.append(ch_value)

    # 4.绘制ch曲线 → 数据的可视化
    # print(ch_list)
    # 4.1创建画布,指定:画布的尺寸
    plt.figure(figsize=(20,10))
    # 4.2设置标题
    plt.title('ch VALUE')
    # 4.3设置x轴的刻度
    plt.xticks(range(0,100,3))
    # 4.4添加x轴 y轴标签
    plt.xlabel('k')
    plt.ylabel('ch')
    # 4.5绘制网格
    plt.grid()
    # 4.6绘制折线图
    # 参1:k值 参2:k值对应的ch值
    plt.plot(range(2,100),ch_list)
    # 4.7显示图形
    plt.show()

# 4.测试
if __name__ == '__main__':
    dm01_sse()
    # dm02_sc()
    # dm03_ch()