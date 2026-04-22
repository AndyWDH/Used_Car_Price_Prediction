import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

# 读取数据集
train_df = pd.read_csv('used_car_train_20200313.csv', sep=' ')
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=' ')

print("深入探索性数据分析开始...")

# 检查 notRepairedDamage 列的特殊值
print("\n=== notRepairedDamage 特殊值分析 ===")
print(f"notRepairedDamage 值计数:")
print(train_df['notRepairedDamage'].value_counts())
print(f"notRepairedDamage 中 '-' 的数量: {(train_df['notRepairedDamage'] == '-').sum()}")

# 将 '-' 替换为 NaN，然后转换为数值型
train_df_processed = train_df.copy()
train_df_processed['notRepairedDamage'] = train_df_processed['notRepairedDamage'].replace('-', np.nan)
train_df_processed['notRepairedDamage'] = pd.to_numeric(train_df_processed['notRepairedDamage'], errors='coerce')

print(f"处理后 notRepairedDamage 值计数:")
print(train_df_processed['notRepairedDamage'].value_counts(dropna=False))

# 深入分析分类特征
categorical_features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'offerType', 'regionCode']

print("\n=== 分类特征值计数统计 ===")
for feat in categorical_features:
    print(f"\n{feat} 特征值计数 (Top 10):")
    print(train_df[feat].value_counts().head(10))

# 分析注册日期
print("\n=== 注册日期(regDate)分析 ===")
train_df['regDate'] = pd.to_numeric(train_df['regDate'])
train_df['regYear'] = (train_df['regDate'] // 10000).astype(int)
print(f"注册年份范围: {train_df['regYear'].min()} - {train_df['regYear'].max()}")
print(f"注册年份分布:")
print(train_df['regYear'].value_counts().sort_index())

# 分析创建日期
print("\n=== 创建日期(creatDate)分析 ===")
train_df['creatDate'] = pd.to_numeric(train_df['creatDate'])
train_df['creatYear'] = (train_df['creatDate'] // 10000).astype(int)
train_df['creatMonth'] = (train_df['creatDate'] % 10000 // 100).astype(int)
print(f"创建年份范围: {train_df['creatYear'].min()} - {train_df['creatYear'].max()}")
print(f"创建月份分布:")
print(train_df['creatMonth'].value_counts().sort_index())

# 更新EDA报告
detailed_eda_content = f"""# 二手车价格预测数据集详细探索性分析(EDA)

## 数据集概览

- 训练集大小: {train_df.shape[0]} 行 × {train_df.shape[1]} 列
- 测试集大小: {test_df.shape[0]} 行 × {test_df.shape[1]} 列

## 特殊值处理

### notRepairedDamage 列处理
原始数据中该列包含 '-' 值，可能表示无未修复损伤。
- 处理前 '-' 值数量: {(train_df['notRepairedDamage'] == '-').sum()}
- 处理后缺失值数量: {train_df_processed['notRepairedDamage'].isna().sum()}

### 数值类型转换
将注册日期和创建日期从整数转换为年份和月份进行分析。

## 分类特征分析

### model（车型）特征
- 唯一值数量: {train_df['model'].nunique()}
- 最常见的车型: 
{train_df['model'].value_counts().head()}

### brand（品牌）特征  
- 唯一值数量: {train_df['brand'].nunique()}
- 最常见的品牌:
{train_df['brand'].value_counts().head()}

### bodyType（车身类型）特征
- 唯一值数量: {train_df['bodyType'].nunique() if train_df['bodyType'].nunique() < 20 else '超过20种'}
- 值分布:
{train_df['bodyType'].value_counts().head(10)}

### fuelType（燃料类型）特征
- 唯一值数量: {train_df['fuelType'].nunique() if train_df['fuelType'].nunique() < 20 else '超过20种'}
- 值分布:
{train_df['fuelType'].value_counts().head(10)}

### gearbox（变速箱）特征
- 唯一值数量: {train_df['gearbox'].nunique()}
- 值分布:
{train_df['gearbox'].value_counts().head(10)}

### seller（销售商）特征
- 值分布:
{train_df['seller'].value_counts()}

### offerType（报价类型）特征
- 值分布:
{train_df['offerType'].value_counts()}

### regionCode（地区码）特征
- 唯一值数量: {train_df['regionCode'].nunique()}
- 最常见的地区码:
{train_df['regionCode'].value_counts().head()}

## 时间特征分析

### 注册年份 (regYear) 分布
- 注册年份范围: {train_df['regYear'].min()} - {train_df['regYear'].max()}
- 注册年份分布:
{train_df['regYear'].value_counts().sort_index()}

### 创建年份与月份 (creatYear, creatMonth) 分布
- 创建年份范围: {train_df['creatYear'].min()} - {train_df['creatYear'].max()}
- 创建月份分布:
{train_df['creatMonth'].value_counts().sort_index()}

## 目标变量与关键特征关系

### 高相关性特征与价格关系
根据前期分析，以下特征与价格相关性较高：
1. v_12 (相关系数: 0.6928)
2. v_8 (相关系数: 0.6858)
3. v_0 (相关系数: 0.6284)
4. regDate (相关系数: 0.6120)

### 注册年份与价格关系
- 不同年份注册车辆的价格统计:
{train_df.groupby('regYear')['price'].agg(['count', 'mean', 'median', 'std']).round(2)}

## 异常值检测

### 价格异常值
- 价格超过Q3+1.5*IQR的数量: {len(train_df[train_df['price'] > train_df['price'].quantile(0.75) + 1.5*(train_df['price'].quantile(0.75) - train_df['price'].quantile(0.25))])}
- 价格低于Q1-1.5*IQR的数量: {len(train_df[train_df['price'] < train_df['price'].quantile(0.25) - 1.5*(train_df['price'].quantile(0.75) - train_df['price'].quantile(0.25))])}

### 功率异常值检测
- 功率最大值: {train_df['power'].max()}
- 功率最小值: {train_df['power'].min()}
- 功率为0的记录数: {len(train_df[train_df['power'] == 0])}

### 公里数异常值检测
- 公里数最大值: {train_df['kilometer'].max()}
- 公里数最小值: {train_df['kilometer'].min()}
- 公里数为0的记录数: {len(train_df[train_df['kilometer'] == 0])}

## 数据质量评估

1. **缺失值**:
   - model: {train_df['model'].isna().sum()} (缺失率: {train_df['model'].isna().sum()/len(train_df):.4f})
   - bodyType: {train_df['bodyType'].isna().sum()} (缺失率: {train_df['bodyType'].isna().sum()/len(train_df):.4f})
   - fuelType: {train_df['fuelType'].isna().sum()} (缺失率: {train_df['fuelType'].isna().sum()/len(train_df):.4f})
   - gearbox: {train_df['gearbox'].isna().sum()} (缺失率: {train_df['gearbox'].isna().sum()/len(train_df):.4f})

2. **数据分布**:
   - 价格严重右偏，均值({train_df['price'].mean():.2f})远大于中位数({train_df['price'].median()})
   - 需要考虑对价格进行对数变换以改善分布

3. **特征工程建议**:
   - 从regDate和creatDate提取更多时间特征
   - 对分类特征进行编码
   - 处理缺失值
   - 考虑异常值处理策略

4. **可视化发现总结**:
   - 价格分布极度右偏，存在极高价格的异常值
   - 注册年份较新的车价格相对较高，符合预期
   - v_12, v_8, v_0 等匿名特征与价格高度相关，是重要的预测变量
   - 公里数与价格呈负相关，符合预期
   - 功率与价格呈正相关，符合预期

"""

with open('详细EDA_二手车价格预测.md', 'w', encoding='utf-8') as f:
    f.write(detailed_eda_content)

print("\n详细EDA分析完成，完整报告已保存到 详细EDA_二手车价格预测.md 文件中")