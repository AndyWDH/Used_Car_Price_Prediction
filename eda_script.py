import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

print("开始读取数据...")
# 读取训练数据集
train_df = pd.read_csv('used_car_train_20200313.csv', sep=' ')
print(f"训练数据集形状: {train_df.shape}")

# 读取测试数据集
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=' ')
print(f"测试数据集形状: {test_df.shape}")

# 显示基本信息
print("\n=== 训练数据集基本信息 ===")
print(train_df.info())

print("\n=== 训练数据集描述性统计 ===")
print(train_df.describe())

print("\n=== 训练数据集前5行 ===")
print(train_df.head())

print("\n=== 训练数据集缺失值统计 ===")
print(train_df.isnull().sum())

print("\n=== 训练数据集目标变量(price)分布 ===")
print(f"价格统计信息:")
print(train_df['price'].describe())
print(f"价格中位数: {train_df['price'].median()}")
print(f"价格均值: {train_df['price'].mean()}")
print(f"价格标准差: {train_df['price'].std()}")
print(f"价格最小值: {train_df['price'].min()}")
print(f"价格最大值: {train_df['price'].max()}")

# 保存EDA结果到Markdown文件
eda_content = f"""# 二手车价格预测数据集探索性分析(EDA)

## 数据集概览

- 训练集大小: {train_df.shape[0]} 行 × {train_df.shape[1]} 列
- 测试集大小: {test_df.shape[0]} 行 × {test_df.shape[1]} 列
- 训练集包含目标变量 price，测试集不包含

## 数据类型统计

{train_df.dtypes.value_counts()}

## 缺失值分析

| 字段名 | 缺失数量 | 缺失比例 |
|--------|----------|----------|
"""

for col in train_df.columns:
    missing_count = train_df[col].isnull().sum()
    missing_ratio = missing_count / len(train_df)
    eda_content += f"| {col} | {missing_count} | {missing_ratio:.4f} |\n"

eda_content += f"""

## 目标变量分析 (price)

- 价格均值: {train_df['price'].mean():.2f}
- 价格中位数: {train_df['price'].median():.2f}
- 价格标准差: {train_df['price'].std():.2f}
- 价格最小值: {train_df['price'].min():.2f}
- 价格最大值: {train_df['price'].max():.2f}
- 价格25%分位数: {train_df['price'].quantile(0.25):.2f}
- 价格75%分位数: {train_df['price'].quantile(0.75):.2f}

## 数值特征分析

以下是主要数值特征的统计摘要：

{train_df.describe()}

## 特征分布初步分析

### 主要特征分布观察：
- regDate（注册日期）：时间序列特征
- model（车型）：离散分类特征
- brand（品牌）：离散分类特征  
- bodyType（车身类型）：离散分类特征
- fuelType（燃料类型）：离散分类特征
- gearbox（变速箱）：离散分类特征
- power（功率）：连续数值特征
- kilometer（公里数）：连续数值特征
- regionCode（地区码）：分类特征
- 15个匿名特征v_0-v_14：经过脱敏处理的特征

## 数据质量问题初步判断

- 检查到某些字段如 'notRepairedDamage' 中存在 '-' 值，这可能需要进一步处理
- 部分特征可能存在异常值，需要可视化进一步确认

## 特征相关性分析

计算数值特征与目标变量 price 的相关性:
"""

# 计算数值特征与价格的相关性
numeric_cols = train_df.select_dtypes(include=[np.number]).columns
correlations = train_df[numeric_cols].corr()['price'].sort_values(ascending=False)

eda_content += "\n| 特征名 | 与价格的相关系数 |\n"
eda_content += "|--------|------------------|\n"
for feat, corr in correlations.items():
    if feat != 'price':  # 排除与自己的相关性
        eda_content += f"| {feat} | {corr:.4f} |\n"

eda_content += """

## 后续分析建议

1. 对 'notRepairedDamage' 中的 '-' 值进行处理
2. 绘制目标变量 price 的分布图，检查是否需要进行对数变换
3. 分析分类特征的分布和与目标变量的关系
4. 检查异常值并决定处理策略
5. 探索特征之间的相关关系
6. 分析时间特征(regDate, creatDate)与价格的关系

"""

with open('EDA_二手车价格预测.md', 'w', encoding='utf-8') as f:
    f.write(eda_content)

print("\nEDA分析完成，详细报告已保存到 EDA_二手车价格预测.md 文件中")

# 创建可视化图表
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 价格分布直方图
axes[0, 0].hist(train_df['price'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('二手车价格分布')
axes[0, 0].set_xlabel('价格')
axes[0, 0].set_ylabel('频次')

# 价格对数分布直方图
axes[0, 1].hist(np.log1p(train_df['price']), bins=50, edgecolor='black', alpha=0.7)
axes[0, 1].set_title('二手车价格对数分布')
axes[0, 1].set_xlabel('log(价格+1)')
axes[0, 1].set_ylabel('频次')

# 公里数与价格散点图
sample_df = train_df.sample(min(1000, len(train_df)))  # 随机采样1000行以提高可视化性能
axes[1, 0].scatter(sample_df['kilometer'], sample_df['price'], alpha=0.5)
axes[1, 0].set_title('公里数与价格关系')
axes[1, 0].set_xlabel('公里数')
axes[1, 0].set_ylabel('价格')

# 功率与价格关系
axes[1, 1].scatter(sample_df['power'], sample_df['price'], alpha=0.5)
axes[1, 1].set_title('功率与价格关系')
axes[1, 1].set_xlabel('功率')
axes[1, 1].set_ylabel('价格')

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()

print("可视化图表已保存为 eda_visualizations.png")