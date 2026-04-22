import pandas as pd

# 验证填充后的数据
print("验证填充后的数据集...")

# 读取填充后的训练集
train_filled = pd.read_csv('used_car_train_filled.csv', sep=' ')
print(f"训练集填充后形状: {train_filled.shape}")
print(f"训练集缺失值总数: {train_filled.isnull().sum().sum()}")

# 检查各个字段的缺失值
print("\\n训练集各字段缺失值:")
train_missing = train_filled.isnull().sum()
for col in train_missing.index:
    if train_missing[col] > 0:
        print(f"{col}: {train_missing[col]}")

# 读取填充后的测试集
test_filled = pd.read_csv('used_car_testB_filled.csv', sep=' ')
print(f"\\n测试集填充后形状: {test_filled.shape}")
print(f"测试集缺失值总数: {test_filled.isnull().sum().sum()}")

# 检查各个字段的缺失值
print("\\n测试集各字段缺失值:")
test_missing = test_filled.isnull().sum()
for col in test_missing.index:
    if test_missing[col] > 0:
        print(f"{col}: {test_missing[col]}")

# 检查 notRepairedDamage 字段的值分布
print(f"\\n训练集 notRepairedDamage 值分布:")
print(train_filled['notRepairedDamage'].value_counts(dropna=False))

print(f"\\n测试集 notRepairedDamage 值分布:")
print(test_filled['notRepairedDamage'].value_counts(dropna=False))

print(f"\\n数据填充验证完成！")