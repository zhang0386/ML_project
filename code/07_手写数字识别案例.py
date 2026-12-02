"""
案例:演示 KNN算法 识别图片,即:手写数字识别案例

介绍:
    每张图片都是由 28 * 28 像素组成的,即:我们的csv文件中每一行都有 784个像素点,表示图片(每个像素)的颜色
    最终构成图像
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib
from collections import Counter
from sklearn.datasets import fetch_openml
import os

# 扩展:忽略警告
import warnings
warnings.filterwarnings('ignore',module='sklearn')  # 参1:忽略警告 参2:忽略的模块
CSV_PATH = './data/手写数字识别.csv'
os.makedirs('./data', exist_ok=True)   # 没有就创建，有就跳过

# 1.定义函数,接收用户传入的索引，展示 该索引对应的图片
def show_digit(idx):
    # 1.获取数据
    def get_data():
        if os.path.exists(CSV_PATH):
            return pd.read_csv(CSV_PATH)
        # 1.1获取数据
        X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=True)
        X = X.iloc[:42000]
        y = y.iloc[:42000].astype(int)
        # 1.2合并成一张表,label 放第一列
        df = X.copy()
        df.insert(0,'label',y)
        # 1.3保存到 ./data/ 目录
        df.to_csv('./data/手写数字识别.csv',index=False)
        return df
    # 1.4打印数据集
    df = get_data()
    # print(df)
    # print(X.shape)  # (42000, 784)
    # print(y.shape)  # (42000,)

    # 2.判断传入的索引是否越界
    if idx < 0 or idx > len(df) - 1:
        print('索引越界!')
        return

    # 3.走到这里,索引没越界,就正常获取数据
    x = df.iloc[:,1:]
    y = df.iloc[:,0]

    # 4.查看用户传入的索引对应的图片 → 是几?
    print(f'该图片对应的数字是:{y.iloc[idx]}')
    print(f'查看所有的标签的分布情况:{Counter(y)}')

    # 5.查看下 用户传入的索引对应的图片 的形状
    print(x.iloc[idx].shape)    # (784,) 要将(784,)转成(28,28)
    # print(x.iloc[idx].values)       # 具体的784个像素点

    # 6.把(784,)转成(28,28)
    x = x.iloc[idx].values.reshape(28,28)
    # print(x)        # 28 * 28像素点

    # 7.具体的绘制灰度图的动作
    plt.imshow(x,cmap='gray')       # 灰度图
    plt.axis('off')                 # 不显示坐标轴
    plt.show()

# 2.定义函数,训练模型,并保存训练好的模型
def train_model():
    # 1.加载数据集
    df = pd.read_csv(CSV_PATH)
    # 2.数据预处理
    # 2.1拆分出特征列
    x = df.iloc[:,1:]
    # 2.2拆分出标签列
    y = df.iloc[:,0]
    # 2.3打印特征列和标签列的形状
    print(f'x的形状:{x.shape}')
    print(f'y的形状:{y.shape}')
    print(f'查看所有的标签的分布情况:{Counter(y)}')
    # 2.4对特征列(拆分前)进行 归一化
    x = x/255
    # 2.5拆分训练集和测试集
    # 参1:特征列 参2:标签列 参3:测试集比例 参4:随机种子 参5:参考y值进行抽取,保持标签的比例(数据均衡)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23,stratify=y)

    # 3.模型训练
    # 3.1创建模型对象
    estimator = KNeighborsClassifier(n_neighbors=3)
    # 3.2模型训练
    estimator.fit(x_train, y_train)

    # 4.模型评估
    print(f'准确率:{estimator.score(x_test, y_test)}')
    print(f'准确率:{accuracy_score(y_test, estimator.predict(x_test))}')

    # 5.保存模型
    # 参1:模型对象
    joblib.dump(estimator,'./model/手写数字识别.pkl')     # pickle文件:Python(Pandas)独有的文件类型
    print('模型保存成功!')

# 3.定义函数,测试模型
def use_model():
    # 1.加载图片
    x = plt.imread('./data/demo.png')       # 28*28像素
    print('读取后:',x.dtype,'min:',x.min(),'max:',x.max(),'mean:',round(x.mean(),3))

    # 2.绘制图片,反色处理
    # plt.imshow(x,cmap='gray')       # 灰度图
    # plt.axis('off')                 # 取消坐标轴
    # plt.show()
    if x.max() > 1.5:
        x = x / 255.0
    if x.mean() > 0.5:
        x = 1 - x
        print('已执行反色')
    print('处理后mean:',round(x.mean(),3))

    # 2.2把处理后的图显示出来,确认模型看到的是'黑底白字'
    plt.imshow(x,cmap='gray')       # 灰度图
    plt.title('what model sees')
    # plt.tight_layout()  # 自动调整子图参数,以使整个图像的边界与子图匹配
    plt.axis('off')                 # 取消坐标轴
    plt.show()

    # 3.加载模型
    estimator = joblib.load('./model/手写数字识别.pkl')

    # 4.模型预测
    # 4.1查看 数据集转换
    print(x.shape)
    print(x.reshape(1,784).shape)
    print(x.reshape(1,-1).shape)        # 语法糖,效果同上

    # 4.2具体的转换动作
    # x = x.reshape(1,-1)/255             # 可能会预测失败,因为读图的时候,像素值可能不是特别精准
    x = x.reshape(1,-1)


    # 4.3模型预测
    y_pre = estimator.predict(x)

    # 4.4打印预测结果
    print('各类概率:',estimator.predict_proba(x).round(3))
    print(f'预测结果:{y_pre}')

# 4.检查模型
def check_model():
    estimator = joblib.load('./model/手写数字识别.pkl')
    df = pd.read_csv(CSV_PATH)
    for i in [0, 100, 200]:   # 随便挑几行
        sample = df.iloc[i, 1:].values.reshape(1, -1) / 255
        print(f'真实标签:{df.iloc[i, 0]}  预测结果:{estimator.predict(sample)}')

# 4.测试
if __name__ == '__main__':
    # 绘制数字
    # show_digit(28)
    # 训练模型
    # train_model()
    # 模型预测(使用模型)
    use_model()
    # 模型检查
    check_model()

# 总结:模型预测效果失败,原因是,它是电脑印刷体，笔画粗细均匀、占满整个画面；而 MNIST 是真人手写，笔画有粗细变化、字形歪斜、四周留白。KNN 用的是原始像素的欧氏距离，对字形风格非常敏感——印刷体和手写体的"分布"差异太大，模型没见过这种字。
# 解决办法:换一张图,或者在源数据集中导出一张图片
