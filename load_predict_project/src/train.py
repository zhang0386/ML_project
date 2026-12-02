# 导包
import os
import pandas as pd
import matplotlib.pyplot as plt
import datetime
from utils.log import Logger
from utils.common import data_preprocessing
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error,mean_absolute_error,root_mean_squared_error,mean_absolute_percentage_error
import joblib

plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['font.size'] = 15

# 1.定义电力负荷模型类,配置日志,获取数据源
class PowerLoadModel:
    # 1.1初始化属性信息
    def __init__(self):
        # 1.2拼接日志文件名
        logfile_name = 'train_' + datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        # 1.3创建日志对象
        self.logfile = Logger('./',logfile_name).get_logger()
        # 测试写一条日志
        # self.logfile.info('开始创建 电力负荷第1条日志')
        # 1.4获取数据源
        self.data_source = data_preprocessing('./data/train.csv')

# 2.查看数据的整体分布情况
def ana_data(data):     # analysis:分析
    """
    1.查看数据整体情况
    2.负荷整体的情况
    3.各个小时的平均负荷趋势,看一下负荷在一天中的变化情况
    4.各个月份的平均负荷趋势,看一下负荷在一年中的变化情况
    5.工作日与周末的平均负荷情况,看一下工作日的负荷与周末的负荷是否有区别
    :param data:数据源
    :return:
    """
    # 0.为了防止会修改源数据,我们做一次拷贝
    ana_data = data.copy()

    # 1.查看数据整体情况
    ana_data.info()

    # 2.负荷整体的情况,直方图
    # 2.1创建画布
    fig = plt.figure(figsize=(20,40))
    # 2.2添加子图
    ax1 = fig.add_subplot(411)
    ax1.hist(ana_data['power_load'],bins=100)   # 负荷 直方图,100个区间
    ax1.set_title('负荷整体分布情况')
    ax1.set_xlabel('负荷')

    # 3.各个小时的平均负荷趋势,看一下负荷在一天中的变化情况
    # 3.1 新增1列,充当小时
    ana_data['hour'] = ana_data['time'].str[11:13]
    # 3.2 根据小时分组,计算平均值
    hour_load_mean = ana_data.groupby('hour',as_index=False)['power_load'].mean()
    # print(hour_load_mean)       # [列1 hour 列2 每小时平均负荷]
    # 3.3 画出折线图
    ax2 = fig.add_subplot(412)
    ax2.plot(hour_load_mean['hour'], hour_load_mean['power_load'])
    ax2.set_title('各小时的平均负荷趋势')
    ax2.set_xlabel('hour')

    # 4.各个月份的平均负荷趋势,看一下负荷在一年中的变化情况
    # 4.1 新增1列,充当月份
    ana_data['month'] = ana_data['time'].str[5:7]
    # 4.2根据月份分组,计算平均值
    month_load_mean = ana_data.groupby('month',as_index=False)['power_load'].mean()
    # print(month_load_mean)      # [列1 month 列2 每月份平均负荷]
    # 4.3画出折线图
    ax3 = fig.add_subplot(413)
    ax3.plot(month_load_mean['month'], month_load_mean['power_load'])
    ax3.set_title('各月份的平均负荷趋势')
    ax3.set_xlabel('month')

    # 5.工作日与周末的平均负荷情况,看一下工作日的负荷与周末的负荷是否有区别
    ana_data['weekday'] = ana_data['time'].apply(lambda x:pd.to_datetime(x).weekday())
    ana_data['is_holiday'] = ana_data['weekday'].apply(lambda x:1 if x in [5,6] else 0) # 0:周一到周五 1:周末
    work_load_mean = ana_data[ana_data['is_holiday'] == 0].power_load.mean()
    holiday_load_mean = ana_data[ana_data['is_holiday'] == 1].power_load.mean()
    ax4 = fig.add_subplot(414)
    ax4.bar(['workday','holiday'],[work_load_mean, holiday_load_mean])
    ax4.set_title('工作日与周末的平均负荷情况')


    plt.savefig('./data/fig/负荷整体的分布情况.png')
    plt.show()

# 3.特征工程(重点)
def feature_engineering(data,logger):
    """
    对给定的数据源,进行特征工程处理,提取出关键的特征
    1.提取出时间特征:小时 月份
    2.提取出相近时间窗口中的负荷特征:step大小窗口的负荷
    3.提取昨日同时刻负荷特征
    4.剔除出现空值的样本
    5.整理时间特征,并返回
    :param data: 数据源
    :param logger: 日志
    :return:
    """
    # 0.先拷贝一份数据,防止会修改源数据
    feature_data = data.copy()

    # 1.提取出时间特征:小时 月份
    feature_data['hour'] = feature_data['time'].str[11:13]
    feature_data['month'] = feature_data['time'].str[5:7]
    # 热编码 one-hot处理 hour 和 month字段
    hour_month_data = pd.get_dummies(feature_data[['hour','month']])
    feature_data = pd.concat([feature_data, hour_month_data], axis=1)
    # print(feature_data.head(10))
    # feature_data.info()

    # 2.提取出相近时间窗口中的负荷特征:step大小窗口的负荷
    # 2.1获取前 1 2 3个小时的负荷
    load_1h_data = feature_data['power_load'].shift(1)
    load_2h_data = feature_data['power_load'].shift(2)
    load_3h_data = feature_data['power_load'].shift(3)
    # 2.2把前几个小时的负荷拼接到一起
    load_shift_data = pd.concat([load_1h_data, load_2h_data, load_3h_data], axis=1)
    # 2.3修改列名
    load_shift_data.columns = ['前1小时','前2小时','前3小时']
    # 2.4把特征拼接到一起
    feature_data = pd.concat([feature_data, load_shift_data], axis=1)
    # print(feature_data.head(10))
    # feature_data.info()

    # 3.提取昨日同时刻负荷特征
    # 演示计算前一天
    # print(pd.to_datetime('2026-11-30') - pd.to_timedelta('1D'))
    # 3.1给特征新增1列,yesterday_time
    feature_data['yesterday_time'] = feature_data['time'].apply(lambda x:(pd.to_datetime(x) - datetime.timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S'))
    # 3.2我们把所有的 日期 和 负荷 拼接成字典,方便查找
    # 格式:{'2013-09-02 00:00:00': 750.75, '2013-09-02 01:00:00': 716.94, '2013-09-02 02:00:00': 712.77, ...}
    time_load_dict = feature_data.set_index('time')['power_load'].to_dict()
    # print(time_load_dict)
    # 3.3新增1列 yesterday_load 表示:昨天的相同时刻的负荷
    feature_data['yesterday_load'] = feature_data['yesterday_time'].apply(lambda x:time_load_dict.get(x))
    print(feature_data.head(30))
    feature_data.info()

    # 4.剔除出现空值的样本
    feature_data = feature_data.dropna()

    # 5.整理时间特征,并返回
    feature_columns = list(hour_month_data.columns) + list(load_shift_data.columns) + ['yesterday_load']
    print(feature_columns)

    # 6.返回结果
    return feature_data,feature_columns

# 4.模型训练 评估 保存
def model_train(data,features,logger):
    """
    1.数据集切分
    2.网格化搜索与交叉验证
    3.模型实例化
    4.模型训练
    5.模型评价
    6.模型保存
    :param data:特征工程处理后的输入数据
    :param features: 特征名称
    :param logger: 日志对象
    :return:
    """
    # logger.info('开始切分数据集')
    # 1.数据集切分
    x = data[features]
    y = data['power_load']
    # print(x.shape,y.shape)
    # print(x.head(10))
    # print(y.head(10))
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=23)

    # # 2.网格化搜索与交叉验证
    # logger.info('---------- 网格搜索 + 交叉验证 寻找最优超参 ----------')
    # logger.info(f'开始时间:{datetime.datetime.now()}')
    # # 2.1 定义参数字典
    # param_dict ={
    #     'n_estimators': [50,100,150,200],
    #     'max_depth': [3,5,6,8],
    #     'learning_rate': [0.01,0.1]
    # }
    # # 2.2 创建XGBoost 模型对象.(Extreme Gradient Boosting Tree,极限梯度提升树)
    # estimator = XGBRegressor()
    # # 2.3 创建网格搜索对象
    # gs = GridSearchCV(estimator, param_grid=param_dict,cv=5)
    # # 2.4 模型训练
    # gs.fit(x_train, y_train)
    # # 2.5 打印最优超参
    # logger.info(f'最优超参组合:{gs.best_params_}')
    # logger.info(f'开始时间:{datetime.datetime.now()}')

    # 3.模型实例化
    estimator = XGBRegressor(n_estimators=200,max_depth=5,learning_rate=0.1)
    # 4.模型训练
    estimator.fit(x_train, y_train)
    y_pred = estimator.predict(x_test)
    # 5.模型评价
    print(f'均方误差:{mean_squared_error(y_test, y_pred)}')
    print(f'均方根误差:{root_mean_squared_error(y_test, y_pred)}')
    print(f'平均绝对误差:{mean_absolute_error(y_test, y_pred)}')
    print(f'平均绝对百分比误差:{mean_absolute_percentage_error(y_test, y_pred)}')

    # 6.模型保存
    joblib.dump(estimator, './model/xgb_20261201.pkl')  # 后缀名一般是.pkl, .pth, .pickle
    logger.info(f'模型保存成功! 保存路径:{os.path.abspath("./model/xgb_20261201.pkl")}')


# 5.测试
if __name__ == '__main__':
    # 5.1创建电力负荷模型类的对象
    pm = PowerLoadModel()

    # 5.2打印数据源
    # print(pm.data_source)

    # 5.3查看数据的整体分布情况
    # ana_data(pm.data_source)

    # 5.4特征工程
    feature_data, feature_columns = feature_engineering(pm.data_source,pm.logfile)

    # 5.5模型训练
    # 参1:处理后的数据集 参2:特征名称列表 参3:日志对象
    model_train(feature_data,feature_columns,pm.logfile)

