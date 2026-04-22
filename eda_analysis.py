import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

# 读取数据
print("读取训练数据...")
train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', engine='python')
print(f"训练数据形状: {train_df.shape}")
print(f"列名: {list(train_df.columns)}")

print("\n读取测试数据...")
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', engine='python')
print(f"测试数据形状: {test_df.shape}")
print(f"列名: {list(test_df.columns)}")

# 基本信息统计
print("\n" + "="*50)
print("训练数据基本信息:")
print(train_df.info())

print("\n" + "="*50)
print("训练数据描述性统计:")
print(train_df.describe())

print("\n" + "="*50)
print("测试数据基本信息:")
print(test_df.info())

print("\n" + "="*50)
print("测试数据描述性统计:")
print(test_df.describe())

# 检查缺失值
print("\n" + "="*50)
print("训练数据缺失值统计:")
print(train_df.isnull().sum().sort_values(ascending=False))

print("\n" + "="*50)
print("测试数据缺失值统计:")
print(test_df.isnull().sum().sort_values(ascending=False))

# 检查重复值
print("\n" + "="*50)
print("训练数据重复行数量:", train_df.duplicated().sum())
print("测试数据重复行数量:", test_df.duplicated().sum())

# 目标变量price的分布分析
print("\n" + "="*50)
print("目标变量price分析:")
price_stats = train_df['price'].describe()
print(price_stats)
print(f"价格偏度: {train_df['price'].skew()}")
print(f"价格峰度: {train_df['price'].kurt()}")

# 检查异常值 - 价格
print(f"价格 > 10000 的记录数量: {(train_df['price'] > 10000).sum()}")
print(f"价格 < 0 的记录数量: {(train_df['price'] < 0).sum()}")

# 创建EDA可视化图表
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. 价格分布直方图
axes[0, 0].hist(train_df['price'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('二手车价格分布直方图')
axes[0, 0].set_xlabel('价格')
axes[0, 0].set_ylabel('频数')

# 2. 价格箱线图
axes[0, 1].boxplot(train_df['price'])
axes[0, 1].set_title('二手车价格箱线图')
axes[0, 1].set_ylabel('价格')

# 3. 注册日期分布
# 提取年份
train_df['regYear'] = pd.to_datetime(train_df['regDate'].astype(str), format='%Y%m%d').dt.year
axes[1, 0].hist(train_df['regYear'], bins=30, edgecolor='black', alpha=0.7)
axes[1, 0].set_title('车辆注册年份分布')
axes[1, 0].set_xlabel('注册年份')
axes[1, 0].set_ylabel('频数')

# 4. 行驶里程分布
axes[1, 1].hist(train_df['kilometer'], bins=30, edgecolor='black', alpha=0.7)
axes[1, 1].set_title('行驶里程分布')
axes[1, 1].set_xlabel('行驶里程(万公里)')
axes[1, 1].set_ylabel('频数')

plt.tight_layout()
plt.savefig('eda_basic_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# 分析分类变量
print("\n" + "="*50)
print("分类变量分析:")
print("bodyType 值分布:")
print(train_df['bodyType'].value_counts().head())

print("\nfuelType 值分布:")
print(train_df['fuelType'].value_counts().head())

print("\ngearbox 值分布:")
print(train_df['gearbox'].value_counts().head())

print("\nbrand 值分布:")
print(train_df['brand'].value_counts().head())

print("\nnotRepairedDamage 值分布:")
print(train_df['notRepairedDamage'].value_counts())

print("\nseller 值分布:")
print(train_df['seller'].value_counts())

print("\nofferType 值分布:")
print(train_df['offerType'].value_counts())

# 价格与分类变量的关系
print("\n" + "="*50)
print("价格与分类变量的关系分析:")

# 价格与车身类型
price_by_bodytype = train_df.groupby('bodyType')['price'].agg(['count', 'mean', 'std']).round(2)
print("各车身类型的价格统计:")
print(price_by_bodytype.head())

# 价格与燃料类型
price_by_fueltype = train_df.groupby('fuelType')['price'].agg(['count', 'mean', 'std']).round(2)
print("\n各燃料类型的价格统计:")
print(price_by_fueltype.head())

# 价格与变速箱类型
price_by_gearbox = train_df.groupby('gearbox')['price'].agg(['count', 'mean', 'std']).round(2)
print("\n各变速箱类型的价格统计:")
print(price_by_gearbox.head())

# 价格与品牌
price_by_brand = train_df.groupby('brand')['price'].agg(['count', 'mean', 'std']).round(2)
print("\n各品牌的价格统计(前10):")
print(price_by_brand.head(10))

# 相关性分析 - 只分析数值型特征
print("\n" + "="*50)
print("数值型特征与价格的相关性分析:")
# 选择数值型特征进行相关性分析
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [col for col in numeric_cols if col != 'SaleID']  # 排除SaleID

# 计算与价格的相关性
price_corr = train_df[numeric_cols].corr()['price'].abs().sort_values(ascending=False)
print("与价格相关性最高的前10个特征:")
print(price_corr.head(10))

# 绘制相关性热力图
plt.figure(figsize=(12, 10))
# 选择与价格相关性最高的15个特征进行可视化
top_corr_features = price_corr.head(15).index.tolist()
top_corr_features = [f for f in top_corr_features if f != 'price']  # 排除price本身
top_corr_features.append('price')  # 添加price

corr_matrix = train_df[top_corr_features].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('与价格相关性最高的特征热力图')
plt.tight_layout()
plt.savefig('price_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("EDA分析完成！")