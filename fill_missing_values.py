import pandas as pd
import numpy as np

# 读取训练和测试数据集
print("开始读取数据集...")
train_df = pd.read_csv('used_car_train_20200313.csv', sep=' ')
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=' ')

print("原始训练集形状:", train_df.shape)
print("原始测试集形状:", test_df.shape)

# 显示原始缺失值情况
print("\n=== 原始训练集缺失值统计 ===")
original_missing_train = train_df.isnull().sum()
for col in original_missing_train.index:
    if original_missing_train[col] > 0:
        print(f"{col}: {original_missing_train[col]} ({original_missing_train[col]/len(train_df)*100:.2f}%)")

print("\n=== 原始测试集缺失值统计 ===")
original_missing_test = test_df.isnull().sum()
for col in original_missing_test.index:
    if original_missing_test[col] > 0:
        print(f"{col}: {original_missing_test[col]} ({original_missing_test[col]/len(test_df)*100:.2f}%)")

print(f"\n=== 特殊值处理: notRepairedDamage ===")
print("训练集'-'值数量:", (train_df['notRepairedDamage'] == '-').sum())
print("测试集'-'值数量:", (test_df['notRepairedDamage'] == '-').sum())

# 处理训练集
train_df_filled = train_df.copy()

# 1. 处理 notRepairedDamage 字段的特殊值 '-'
train_df_filled['notRepairedDamage'] = train_df_filled['notRepairedDamage'].replace('-', np.nan)
train_df_filled['notRepairedDamage'] = pd.to_numeric(train_df_filled['notRepairedDamage'], errors='coerce')

# 2. 使用众数填充缺失值
columns_to_fill = ['model', 'bodyType', 'fuelType', 'gearbox', 'notRepairedDamage']

for col in columns_to_fill:
    if col in train_df_filled.columns:
        mode_value = train_df_filled[col].mode()[0]  # 获取众数
        missing_before = train_df_filled[col].isnull().sum()
        train_df_filled[col].fillna(mode_value, inplace=True)
        missing_after = train_df_filled[col].isnull().sum()
        print(f"训练集 {col}: 用众数 {mode_value} 填充了 {missing_before - missing_after} 个缺失值")

# 处理测试集
test_df_filled = test_df.copy()

# 1. 处理 notRepairedDamage 字段的特殊值 '-'
test_df_filled['notRepairedDamage'] = test_df_filled['notRepairedDamage'].replace('-', np.nan)
test_df_filled['notRepairedDamage'] = pd.to_numeric(test_df_filled['notRepairedDamage'], errors='coerce')

# 2. 使用训练集的众数填充测试集（确保一致性）
for col in columns_to_fill:
    if col in test_df_filled.columns:
        # 使用训练集的众数来填充测试集
        mode_value = train_df[col].mode()[0] if col != 'notRepairedDamage' else train_df['notRepairedDamage'].replace('-', np.nan).mode()[0]
        missing_before = test_df_filled[col].isnull().sum()
        test_df_filled[col].fillna(mode_value, inplace=True)
        missing_after = test_df_filled[col].isnull().sum()
        print(f"测试集 {col}: 用众数 {mode_value} 填充了 {missing_before - missing_after} 个缺失值")

# 验证填充结果
print("\n=== 填充后训练集缺失值统计 ===")
filled_missing_train = train_df_filled.isnull().sum()
for col in filled_missing_train.index:
    if filled_missing_train[col] > 0:
        print(f"{col}: {filled_missing_train[col]} ({filled_missing_train[col]/len(train_df_filled)*100:.2f}%)")
if filled_missing_train.sum() == 0:
    print("训练集所有指定字段的缺失值已填充完成")

print("\n=== 填充后测试集缺失值统计 ===")
filled_missing_test = test_df_filled.isnull().sum()
for col in filled_missing_test.index:
    if filled_missing_test[col] > 0:
        print(f"{col}: {filled_missing_test[col]} ({filled_missing_test[col]/len(test_df_filled)*100:.2f}%)")
if filled_missing_test.sum() == 0:
    print("测试集所有指定字段的缺失值已填充完成")

# 保存填充后的数据集
print("\n保存填充后的数据集...")
train_df_filled.to_csv('used_car_train_filled.csv', sep=' ', index=False)
test_df_filled.to_csv('used_car_testB_filled.csv', sep=' ', index=False)

print("数据填充完成！")
print("填充后的训练集形状:", train_df_filled.shape)
print("填充后的测试集形状:", test_df_filled.shape)

# 生成填充报告
report_content = f"""# 缺失值填充报告

## 数据集信息
- 训练集原始形状: {train_df.shape}
- 测试集原始形状: {test_df.shape}

## 填充前缺失值统计

### 训练集
{original_missing_train[original_missing_train > 0].to_string()}

### 测试集
{original_missing_test[original_missing_test > 0].to_string()}

## 填充方法
- 使用众数填充以下字段的缺失值：
  - model
  - bodyType
  - fuelType
  - gearbox
  - notRepairedDamage

## 处理步骤
1. 将 'notRepairedDamage' 字段中的 '-' 值替换为 NaN
2. 使用训练集的众数填充训练集和测试集中的缺失值
3. 确保训练集和测试集的填充策略一致

## 填充后验证
- 填充后训练集缺失值总数: {train_df_filled.isnull().sum().sum()}
- 填充后测试集缺失值总数: {test_df_filled.isnull().sum().sum()}

## 生成的文件
- 训练集填充后数据: used_car_train_filled.csv
- 测试集填充后数据: used_car_testB_filled.csv

## 注意事项
1. 'notRepairedDamage' 字段中的 '-' 值被转换为 NaN，然后用众数填充
2. 所有填充操作都基于训练集的统计信息，确保测试集的处理方式与训练集一致
3. 填充后的数据已保存，可以用于后续建模
"""

with open('缺失值填充报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("填充报告已保存到 '缺失值填充报告.md' 文件中")