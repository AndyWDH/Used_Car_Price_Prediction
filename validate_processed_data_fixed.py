import pandas as pd
import numpy as np

print("验证处理后的数据...")

# 读取处理后的数据
train_processed = pd.read_csv('used_car_train_processed.csv', sep=' ')
test_processed = pd.read_csv('used_car_testB_processed.csv', sep=' ')

print(f"处理后的训练集形状: {train_processed.shape}")
print(f"处理后的测试集形状: {test_processed.shape}")

# 检查新增的对数价格列
if 'log_price' in train_processed.columns:
    print("\\n对数价格统计:")
    print(f"最小值: {train_processed['log_price'].min():.2f}")
    print(f"最大值: {train_processed['log_price'].max():.2f}")
    print(f"均值: {train_processed['log_price'].mean():.2f}")
    print(f"标准差: {train_processed['log_price'].std():.2f}")

# 检查处理后的功率和公里数
print("\\n处理后的功率字段统计:")
print(f"最小值: {train_processed['power'].min():.2f}")
print(f"最大值: {train_processed['power'].max():.2f}")
print(f"均值: {train_processed['power'].mean():.2f}")

print("\\n处理后的公里数字段统计:")
print(f"最小值: {train_processed['kilometer'].min():.2f}")
print(f"最大值: {train_processed['kilometer'].max():.2f}")
print(f"均值: {train_processed['kilometer'].mean():.2f}")

# 对比处理前后的价格分布
train_original = pd.read_csv('used_car_train_filled.csv', sep=' ')
print("\\n=== 价格分布对比 ===")
print(f"原始价格 - 最小值: {train_original['price'].min()}, 最大值: {train_original['price'].max()}")
print(f"原始价格 - 均值: {train_original['price'].mean():.2f}, 标准差: {train_original['price'].std():.2f}")
print(f"处理后价格 - 最小值: {train_processed['price'].min()}, 最大值: {train_processed['price'].max()}")
print(f"处理后价格 - 均值: {train_processed['price'].mean():.2f}, 标准差: {train_processed['price'].std():.2f}")

print("\\n验证完成！")