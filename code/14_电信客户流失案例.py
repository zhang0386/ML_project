"""
案例:
    通过逻辑回归算法,针对于电信用户数据建模,进行流失预测分析
"""
# 导包
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report # 准确率 精确率 召回率 F1值 分类评估报告

# 0.处理源数据
def dm0_data_csv():
    # 读取原始数据,官方获取
    df_raw = pd.read_csv('./data/Telco-Customer-Churn.csv')

    # ========== 开始转换，得到目标图的结构 ==========
    df = df_raw.copy(True)

    # 1. 处理总费用，转浮点，空值填充
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # 2. Partner_att：Partner Yes=1 No=0
    df['Partner_att'] = (df['Partner'] == 'Yes').astype(int)
    # 3. Dependents_att：Dependents Yes=1 No=0
    df['Dependents_att'] = (df['Dependents'] == 'Yes').astype(int)
    # 4. landline：固话服务（PhoneService=Yes）
    df['landline'] = (df['PhoneService'] == 'Yes').astype(int)

    # 5. internet_att：互联网是DSL（ATT宽带）；internet_other：光纤Fiber optic
    df['internet_att'] = (df['InternetService'] == 'DSL').astype(int)
    df['internet_other'] = (df['InternetService'] == 'Fiber optic').astype(int)

    # 6. StreamingTV、StreamingMovies 直接0/1编码
    df['StreamingTV'] = (df['StreamingTV'] == 'Yes').astype(int)
    df['StreamingMovies'] = (df['StreamingMovies'] == 'Yes').astype(int)

    # 7. 合同类型：Contract_Month（按月），Contract_1YR（一年合约）
    df['Contract_Month'] = (df['Contract'] == 'Month-to-month').astype(int)
    df['Contract_1YR'] = (df['Contract'] == 'One year').astype(int)

    # 8. 支付方式独热编码
    df['PaymentBank'] = (df['PaymentMethod'] == 'Bank transfer (automatic)').astype(int)
    df['PaymentCreditcard'] = (df['PaymentMethod'] == 'Credit card (automatic)').astype(int)
    df['PaymentElectronic'] = (df['PaymentMethod'] == 'Electronic check').astype(int)

    # 9. 保留需要的列，顺序和你截图完全一致
    target_cols = [
        'Churn', 'gender', 'Partner_att', 'Dependents_att', 'landline', 'internet_att', 'internet_other',
        'StreamingTV', 'StreamingMovies', 'Contract_Month', 'Contract_1YR',
        'PaymentBank', 'PaymentCreditcard', 'PaymentElectronic', 'MonthlyCharges', 'TotalCharges'
    ]
    df_result = df[target_cols].copy()

    # 查看信息
    print(df_result.info())

    # 保存成csv
    df_result.to_csv("./data/churn.csv", index=False)

# 1.定义函数,演示:数据的预处理
def dm01_data_preprocess():
    # 1.1读取csv文件数据
    churn_df = pd.read_csv('./data/churn.csv')

    # 1.2查看df对象
    print(churn_df.shape)
    # churn_df.info()
    # print(churn_df.head(5))

    # 1.3因为Churn 和 gender列是字符串,所以需要进行one-hot编码(热编码处理)
    churn_df = pd.get_dummies(churn_df, columns=['Churn','gender'])
    # churn_df.info()
    # print(churn_df.head(5))

    # 1.4删除one-hot处理后,冗余的列
    # 参1:要删除的列 参2:表示删除列 参3:表示直接修改源数据
    churn_df.drop(['Churn_No','gender_Male'],axis=1,inplace=True)
    # churn_df.info()
    # print(churn_df.head(5))

    # 1.5修改列名,将Churn_Yes → flag,充当标签
    churn_df.rename(columns={'Churn_Yes':'flag'},inplace=True)
    churn_df.info()
    print(churn_df.head(5))     # False:不流失 True:流失

    # 1.6查看数据值分布
    print(churn_df.flag.value_counts())     # False : 5174 True : 1869

# 2.定义函数,演示:数据的可视化
def dm02_data_visualization():
    # 1.读取csv文件,获取df对象
    churn_df = pd.read_csv('./data/churn.csv')
    # 2.对str类型的列(数据)做one-hot热编码处理
    churn_df = pd.get_dummies(churn_df, columns=['Churn','gender'])
    # 3.删除冗余的列
    churn_df.drop(['Churn_No','gender_Male'],axis=1,inplace=True)
    # 4.修改列名
    churn_df.rename(columns={'Churn_Yes':'flag'},inplace=True)
    # 5.查看数据分布情况
    print(churn_df.flag.value_counts())
    # 6.查看列名,方便抽取特征
    print(churn_df.columns)

    # 7.数据可视化,绘制 计数柱状图
    # 参1:数据集 参2:x轴的列名(月度会员) 参3:hue表示分组,根据分组进行绘制
    sns.countplot(data=churn_df,x='Contract_Month',hue='flag')
    plt.show()

# 3.定义函数,演示:逻辑回归算法的模型训练,预测,评估
def dm03_logistic_regression():
    # 1.加载数据集
    churn_df = pd.read_csv('./data/churn.csv')

    # 2.数据预处理
    # 2.1对str类型的列(数据)做one-hot热编码处理
    churn_df = pd.get_dummies(churn_df, columns=['Churn','gender'])
    # 2.2删除冗余的列
    churn_df.drop(['Churn_No','gender_Male'],axis=1,inplace=True)
    # 2.3修改列名
    churn_df.rename(columns={'Churn_Yes':'flag'},inplace=True)
    # 2.4提取特征列 和 标签列
    # x的特征列:月度会员 , 是否有互联网服务 , 是否是电子支付
    x = churn_df[['Contract_Month','internet_other','PaymentElectronic']]
    y = churn_df['flag']
    # print(f'y值:{y}')
    # 2.5划分训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23)

    # 3.特征工程(例如:特征提取,特征预处理→ 归一化,标准化...)

    # 4.模型训练
    # 4.1创建模型对象
    estimator = LogisticRegression()
    # 4.2模型训练
    estimator.fit(x_train, y_train)

    # 5.模型预测
    y_pred = estimator.predict(x_test)
    print(f'预测值为:{y_pred}')

    # 6.模型评估
    print(f'准确率:{estimator.score(x_test, y_test)}') # 预测前,0.7679205110007097
    print(f'准确率:{accuracy_score(y_test, y_pred)}')  # 预测后,0.7679205110007097

    print(f'精确率:{precision_score(y_test, y_pred)}')
    print(f'召回率:{recall_score(y_test, y_pred)}')
    print(f'F1值:{f1_score(y_test, y_pred)}')

    # macro avg:宏平均,即:不考虑样本权重,直接求平均,适用于:数据均衡的情况
    #weighted avg:样本权重平均,即:考虑样本权重,求,平均值,适用于:数据不均衡的情况
    print(f'分类评估报告:\n{classification_report(y_test, y_pred)}')

# 4.测试
if __name__ == '__main__':
    # dm0_data_csv()
    # dm01_data_preprocess()
    # dm02_data_visualization()
    dm03_logistic_regression()
