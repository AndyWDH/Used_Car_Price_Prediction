import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
plt.rcParams['figure.figsize'] = (12, 8)

# 读取数据集
train_df = pd.read_csv('used_car_train_20200313.csv', sep=' ')

# 创建年份列
train_df['regDate'] = pd.to_numeric(train_df['regDate'])
train_df['regYear'] = (train_df['regDate'] // 10000).astype(int)

# 绘制综合可视化图表
fig = plt.figure(figsize=(20, 24))

# 1. 价格分布
plt.subplot(4, 3, 1)
plt.hist(train_df['price'], bins=100, edgecolor='black', alpha=0.7)
plt.title('二手车价格分布')
plt.xlabel('价格')
plt.ylabel('频次')

# 2. 价格对数分布
plt.subplot(4, 3, 2)
plt.hist(np.log1p(train_df['price']), bins=100, edgecolor='black', alpha=0.7)
plt.title('二手车价格对数分布')
plt.xlabel('log(价格+1)')
plt.ylabel('频次')

# 3. 公里数与价格关系
sample_df = train_df.sample(min(5000, len(train_df)))
plt.subplot(4, 3, 3)
plt.scatter(sample_df['kilometer'], sample_df['price'], alpha=0.5)
plt.title('公里数与价格关系')
plt.xlabel('公里数')
plt.ylabel('价格')

# 4. 功率与价格关系
plt.subplot(4, 3, 4)
plt.scatter(sample_df['power'], sample_df['price'], alpha=0.5)
plt.title('功率与价格关系')
plt.xlabel('功率')
plt.ylabel('价格')

# 5. 注册年份与价格箱线图（抽取部分年份）
plt.subplot(4, 3, 5)
years_to_show = sorted(train_df['regYear'].unique())[-10:]  # 显示最近10年
yearly_price_data = [train_df[train_df['regYear'] == year]['price'] for year in years_to_show]
plt.boxplot(yearly_price_data, labels=years_to_show)
plt.title('注册年份与价格关系（最近10年）')
plt.xlabel('注册年份')
plt.ylabel('价格')
plt.xticks(rotation=45)

# 6. 车身类型与价格箱线图
plt.subplot(4, 3, 6)
bodytype_price_data = []
bodytype_labels = []
for bt in sorted(train_df['bodyType'].dropna().unique()):
    if len(bodytype_price_data) < 8:  # 只显示前8种车身类型
        bodytype_price_data.append(train_df[train_df['bodyType'] == bt]['price'])
        bodytype_labels.append(bt)
plt.boxplot(bodytype_price_data, labels=bodytype_labels)
plt.title('车身类型与价格关系')
plt.xlabel('车身类型')
plt.ylabel('价格')

# 7. 燃料类型与价格箱线图
plt.subplot(4, 3, 7)
fueltype_price_data = []
fueltype_labels = []
for ft in sorted(train_df['fuelType'].dropna().unique()):
    if len(fueltype_price_data) < 6:  # 只显示前6种燃料类型
        fueltype_price_data.append(train_df[train_df['fuelType'] == ft]['price'])
        fueltype_labels.append(ft)
plt.boxplot(fueltype_price_data, labels=fueltype_labels)
plt.title('燃料类型与价格关系')
plt.xlabel('燃料类型')
plt.ylabel('价格')

# 8. 变速箱与价格箱线图
plt.subplot(4, 3, 8)
gearbox_price_data = []
gearbox_labels = []
for gt in sorted(train_df['gearbox'].dropna().unique()):
    gearbox_price_data.append(train_df[train_df['gearbox'] == gt]['price'])
    gearbox_labels.append(gt)
plt.boxplot(gearbox_price_data, labels=gearbox_labels)
plt.title('变速箱类型与价格关系')
plt.xlabel('变速箱类型')
plt.ylabel('价格')

# 9. 未修复损伤与价格
plt.subplot(4, 3, 9)
damage_price_data = []
damage_labels = []
for damage in train_df['notRepairedDamage'].unique():
    damage_price_data.append(train_df[train_df['notRepairedDamage'] == damage]['price'])
    damage_labels.append(str(damage))
plt.boxplot(damage_price_data, labels=damage_labels)
plt.title('未修复损伤与价格关系')
plt.xlabel('未修复损伤')
plt.ylabel('价格')

# 10. 品牌与价格（Top 10品牌）
plt.subplot(4, 3, 10)
top_brands = train_df['brand'].value_counts().head(10).index
brand_price_data = [train_df[train_df['brand'] == brand]['price'] for brand in top_brands]
plt.boxplot(brand_price_data, labels=top_brands)
plt.title('品牌与价格关系（Top 10）')
plt.xlabel('品牌')
plt.ylabel('价格')
plt.xticks(rotation=45)

# 11. 相关性最高的特征与价格散点图 (v_12)
plt.subplot(4, 3, 11)
plt.scatter(sample_df['v_12'], sample_df['price'], alpha=0.5)
plt.title('v_12 与价格关系（最高相关性特征）')
plt.xlabel('v_12')
plt.ylabel('价格')

# 12. 相关性最高的特征与价格散点图 (v_8)
plt.subplot(4, 3, 12)
plt.scatter(sample_df['v_8'], sample_df['price'], alpha=0.5)
plt.title('v_8 与价格关系（第二高相关性特征）')
plt.xlabel('v_8')
plt.ylabel('价格')

plt.tight_layout()
plt.savefig('综合可视化图表.png', dpi=300, bbox_inches='tight')
plt.show()

print("综合可视化图表已保存为 综合可视化图表.png")

# 创建相关性热力图
plt.figure(figsize=(12, 10))
# 选择与价格相关性最高的10个特征进行热力图分析
correlation_features = ['price', 'v_12', 'v_8', 'v_0', 'regDate', 'gearbox', 'bodyType', 'power', 'fuelType', 'model']
corr_matrix = train_df[correlation_features].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f')
plt.title('主要特征相关性热力图')
plt.tight_layout()
plt.savefig('特征相关性热力图.png', dpi=300, bbox_inches='tight')
plt.show()

print("特征相关性热力图已保存为 特征相关性热力图.png")