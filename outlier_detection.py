import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("开始异常值分析和处理...")

# 读取填充后的数据集
train_df = pd.read_csv('used_car_train_filled.csv', sep=' ')
test_df = pd.read_csv('used_car_testB_filled.csv', sep=' ')

print("数据集形状:")
print(f"训练集: {train_df.shape}")
print(f"测试集: {test_df.shape}")

# 识别数值型列
numeric_columns = train_df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\n数值型列: {numeric_columns}")

# 异常值检测 - 使用IQR方法
def detect_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers, lower_bound, upper_bound

print("\n=== 异常值检测结果 (使用IQR方法) ===")

outlier_info = {}
for col in numeric_columns:
    outliers, lower, upper = detect_outliers_iqr(train_df, col)
    outlier_info[col] = {
        'count': len(outliers),
        'percentage': len(outliers) / len(train_df) * 100,
        'lower_bound': lower,
        'upper_bound': upper
    }
    print(f"{col}: {len(outliers)} 个异常值 ({len(outliers)/len(train_df)*100:.2f}%)")

# 特别关注价格字段
print(f"\n=== 价格字段异常值详情 ===")
price_outliers, price_lower, price_upper = detect_outliers_iqr(train_df, 'price')
print(f"价格异常值范围: 小于 {price_lower:.2f} 或大于 {price_upper:.2f}")
print(f"价格异常值统计:")
print(f"  - 低于下界的数量: {len(train_df[train_df['price'] < price_lower])}")
print(f"  - 高于上界的数量: {len(train_df[train_df['price'] > price_upper])}")
print(f"  - 最小值: {train_df['price'].min()}")
print(f"  - 最大值: {train_df['price'].max()}")
print(f"  - 75%分位数: {train_df['price'].quantile(0.75)}")
print(f"  - 25%分位数: {train_df['price'].quantile(0.25)}")

# 价格对数变换分析
print(f"\n=== 价格对数变换分析 ===")
log_price = np.log1p(train_df['price'])
log_price_outliers, log_price_lower, log_price_upper = detect_outliers_iqr(pd.DataFrame({'log_price': log_price}), 'log_price')
print(f"对数价格异常值: {len(log_price_outliers)} 个 ({len(log_price_outliers)/len(train_df)*100:.2f}%)")
print(f"对数价格范围: {log_price.min():.2f} - {log_price.max():.2f}")

# 功率字段异常值分析
print(f"\n=== 功率字段异常值详情 ===")
power_outliers, power_lower, power_upper = detect_outliers_iqr(train_df, 'power')
print(f"功率异常值范围: 小于 {power_lower:.2f} 或大于 {power_upper:.2f}")
print(f"功率异常值统计:")
print(f"  - 最小值: {train_df['power'].min()}")
print(f"  - 最大值: {train_df['power'].max()}")
print(f"  - 等于0的数量: {len(train_df[train_df['power'] == 0])}")
print(f"  - 异常值数量: {len(power_outliers)}")

# 公里数字段异常值分析
print(f"\n=== 公里数字段异常值详情 ===")
km_outliers, km_lower, km_upper = detect_outliers_iqr(train_df, 'kilometer')
print(f"公里数异常值范围: 小于 {km_lower:.2f} 或大于 {km_upper:.2f}")
print(f"公里数异常值统计:")
print(f"  - 最小值: {train_df['kilometer'].min()}")
print(f"  - 最大值: {train_df['kilometer'].max()}")
print(f"  - 异常值数量: {len(km_outliers)}")

# 选择要处理异常值的列（特别是对建模影响较大的）
columns_to_process = ['price', 'power', 'kilometer'] + [col for col in numeric_columns if col.startswith('v_')]

# 创建处理后的数据副本
train_processed = train_df.copy()
test_processed = test_df.copy()

print(f"\n=== 异常值处理策略 ===")

# 对价格字段应用对数变换
train_processed['log_price'] = np.log1p(train_processed['price'])
print("1. 对价格应用对数变换 (log1p)")

# 处理功率为0的情况（可能是缺失值）
zero_power_count = len(train_processed[train_processed['power'] == 0])
if zero_power_count > 0:
    median_power = train_processed[train_processed['power'] > 0]['power'].median()
    train_processed['power'] = train_processed['power'].replace(0, median_power)
    test_processed['power'] = test_processed['power'].replace(0, median_power)
    print(f"2. 将 {zero_power_count} 个功率为0的值替换为非零功率的中位数 ({median_power})")

# 对异常值处理 - 使用上下界截断法（winsorizing）
for col in ['power', 'kilometer']:
    Q1 = train_processed[col].quantile(0.25)
    Q3 = train_processed[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # 记录处理前的范围
    original_range = (train_processed[col].min(), train_processed[col].max())
    
    # 截断异常值
    train_processed[col] = np.clip(train_processed[col], lower_bound, upper_bound)
    test_processed[col] = np.clip(test_processed[col], lower_bound, upper_bound)
    
    print(f"3. {col} 字段: 将异常值截断到 [{lower_bound:.2f}, {upper_bound:.2f}] 范围内 (原范围: [{original_range[0]:.2f}, {original_range[1]:.2f}])")

# 保存处理后的数据
train_processed.to_csv('used_car_train_processed.csv', sep=' ', index=False)
test_processed.to_csv('used_car_testB_processed.csv', sep=' ', index=False)

print(f"\n=== 处理后的异常值检测 ===")
for col in ['price', 'power', 'kilometer']:
    if col in ['power', 'kilometer']:
        outliers, lower, upper = detect_outliers_iqr(train_processed, col)
        print(f"处理后 {col} 的异常值: {len(outliers)} 个 ({len(outliers)/len(train_processed)*100:.2f}%)")

# 生成异常值处理报告
report_content = f"""# 异常值处理报告

## 数据集信息
- 训练集形状: {train_df.shape}
- 测试集形状: {test_df.shape}

## 异常值检测方法
使用IQR（四分位距）方法，异常值定义为小于Q1-1.5*IQR或大于Q3+1.5*IQR的值

## 各字段异常值情况

| 字段 | 异常值数量 | 异常值比例 |
|------|------------|------------|
"""

for col in numeric_columns:
    report_content += f"| {col} | {outlier_info[col]['count']} | {outlier_info[col]['percentage']:.2f}% |\n"

report_content += f"""
## 重点关注字段

### 价格字段
- 异常值数量: {len(price_outliers)} ({len(price_outliers)/len(train_df)*100:.2f}%)
- 异常值范围: 小于 {price_lower:.2f} 或大于 {price_upper:.2f}
- 实际范围: {train_df['price'].min():.2f} - {train_df['price'].max():.2f}
- 价格分布极度右偏，建议使用对数变换

### 功率字段
- 异常值数量: {len(power_outliers)} ({len(power_outliers)/len(train_df)*100:.2f}%)
- 值为0的数量: {len(train_df[train_df['power'] == 0])} (可能为缺失值)
- 实际范围: {train_df['power'].min():.2f} - {train_df['power'].max():.2f}

### 公里数字段
- 异常值数量: {len(km_outliers)} ({len(km_outliers)/len(train_df)*100:.2f}%)
- 实际范围: {train_df['kilometer'].min():.2f} - {train_df['kilometer'].max():.2f}

## 处理策略

### 1. 价格字段
- 应用对数变换 log(1+x)，改善右偏分布
- 对数变换后异常值数量: {len(log_price_outliers)} ({len(log_price_outliers)/len(train_df)*100:.2f}%)

### 2. 功率字段
- 将值为0的数据（{zero_power_count}个）替换为非零功率的中位数 {median_power}
- 对异常值进行截断处理

### 3. 公里数字段
- 对异常值进行截断处理

## 处理结果
- 生成处理后的训练集: used_car_train_processed.csv
- 生成处理后的测试集: used_car_testB_processed.csv

## 建议
1. 价格字段高度右偏，对数变换是必要的
2. 功率字段中为0的值可能表示缺失，需要谨慎处理
3. 对于高度异常的值，截断比直接删除更合适，以保留更多信息
4. 可以考虑对其他数值字段也应用类似的处理方法
"""

with open('异常值处理报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("异常值处理完成！")
print("处理后的数据已保存为:")
print("- used_car_train_processed.csv")
print("- used_car_testB_processed.csv")
print("详细处理报告已保存为: 异常值处理报告.md")