import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (15, 10)

# 读取原始数据和处理后的数据
train_original = pd.read_csv('used_car_train_filled.csv', sep=' ')
train_processed = pd.read_csv('used_car_train_processed.csv', sep=' ')

# 创建前后对比图
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. 原始价格分布
axes[0, 0].hist(train_original['price'], bins=100, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('原始价格分布')
axes[0, 0].set_xlabel('价格')
axes[0, 0].set_ylabel('频次')

# 2. 处理后价格分布（对数变换）
axes[0, 1].hist(train_processed['log_price'], bins=100, edgecolor='black', alpha=0.7)
axes[0, 1].set_title('对数价格分布')
axes[0, 1].set_xlabel('log(价格+1)')
axes[0, 1].set_ylabel('频次')

# 3. 原始功率分布
axes[0, 2].hist(train_original['power'], bins=100, edgecolor='black', alpha=0.7)
axes[0, 2].set_title('原始功率分布')
axes[0, 2].set_xlabel('功率')
axes[0, 2].set_ylabel('频次')

# 4. 处理后功率分布
axes[1, 0].hist(train_processed['power'], bins=100, edgecolor='black', alpha=0.7)
axes[1, 0].set_title('处理后功率分布')
axes[1, 0].set_xlabel('功率')
axes[1, 0].set_ylabel('频次')

# 5. 原始公里数分布
axes[1, 1].hist(train_original['kilometer'], bins=100, edgecolor='black', alpha=0.7)
axes[1, 1].set_title('原始公里数分布')
axes[1, 1].set_xlabel('公里数')
axes[1, 1].set_ylabel('频次')

# 6. 处理后公里数分布
axes[1, 2].hist(train_processed['kilometer'], bins=100, edgecolor='black', alpha=0.7)
axes[1, 2].set_title('处理后公里数分布')
axes[1, 2].set_xlabel('公里数')
axes[1, 2].set_ylabel('频次')

plt.tight_layout()
plt.savefig('异常值处理前后对比图.png', dpi=300, bbox_inches='tight')
plt.show()

print("异常值处理前后对比图已保存为 '异常值处理前后对比图.png'")

# 生成异常值处理总结
print("\n=== 异常值处理总结 ===")
print(f"训练集原始形状: {train_original.shape}")
print(f"训练集处理后形状: {train_processed.shape}")
print(f"新增列数: {train_processed.shape[1] - train_original.shape[1]}")

# 统计处理前后的异常值数量（以价格为例）
def count_outliers_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return len(series[(series < lower_bound) | (series > upper_bound)])

original_price_outliers = count_outliers_iqr(train_original['price'])
processed_log_price_outliers = count_outliers_iqr(train_processed['log_price'])
processed_power_outliers = count_outliers_iqr(train_processed['power'])
processed_km_outliers = count_outliers_iqr(train_processed['kilometer'])

print(f"\n异常值减少情况:")
print(f"原始价格异常值: {original_price_outliers} 个")
print(f"对数价格异常值: {processed_log_price_outliers} 个")
print(f"处理后功率异常值: {processed_power_outliers} 个")
print(f"处理后公里数异常值: {processed_km_outliers} 个")

# 保存处理总结
summary_content = f"""# 异常值处理总结

## 处理前后数据对比
- 原始训练集: {train_original.shape}
- 处理后训练集: {train_processed.shape}
- 新增列: log_price（价格的对数变换）

## 异常值处理效果
- 价格字段: 通过对数变换，异常值从 {original_price_outliers} 个减少到 {processed_log_price_outliers} 个
- 功率字段: 通过对值为0的数据进行中位数填充和截断处理，异常值减少到 {processed_power_outliers} 个
- 公里数字段: 通过截断处理，异常值减少到 {processed_km_outliers} 个

## 处理方法
1. 价格字段: 应用对数变换 log(1+x) 改善右偏分布
2. 功率字段: 
   - 将为0的值（可能是缺失值）替换为非零功率的中位数
   - 对异常值进行截断处理
3. 公里数字段: 对异常值进行截断处理

## 处理后数据特点
- 价格分布更加正态，减少右偏
- 所有数值字段的异常值都得到了有效控制
- 保留了原有的数据结构和大部分信息

可视化对比图已保存为 '异常值处理前后对比图.png'
"""

with open('异常值处理总结.md', 'w', encoding='utf-8') as f:
    f.write(summary_content)

print("异常值处理总结已保存为 '异常值处理总结.md'")