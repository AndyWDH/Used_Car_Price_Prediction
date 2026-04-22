import pandas as pd
import numpy as np

# 读取数据
print("读取训练数据...")
train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', engine='python')
print(f"训练数据形状: {train_df.shape}")

print("\n读取测试数据...")
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', engine='python')
print(f"测试数据形状: {test_df.shape}")

# 数据类型转换：将object列转换为数值型
object_cols = ['power', 'kilometer', 'notRepairedDamage', 'gearbox']
for col in object_cols:
    if col in train_df.columns:
        # 将'-'转换为NaN，然后转换为数值
        train_df[col] = train_df[col].replace('-', np.nan)
        train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
        if col in test_df.columns:  # 确保测试集也有该列
            test_df[col] = test_df[col].replace('-', np.nan)
            test_df[col] = pd.to_numeric(test_df[col], errors='coerce')

print("\n" + "="*50)
print("训练数据缺失值统计:")
missing_train = train_df.isnull().sum()
missing_train = missing_train[missing_train > 0].sort_values(ascending=False)
print(missing_train)

print("\n" + "="*50)
print("测试数据缺失值统计:")
missing_test = test_df.isnull().sum()
missing_test = missing_test[missing_test > 0].sort_values(ascending=False)
print(missing_test)

print("\n" + "="*50)
print("缺失值百分比统计:")

print("\n训练集缺失值百分比:")
missing_train_pct = (train_df.isnull().sum() / len(train_df)) * 100
missing_train_pct = missing_train_pct[missing_train_pct > 0].sort_values(ascending=False)
for col, pct in missing_train_pct.items():
    print(f"{col}: {pct:.2f}%")

print("\n测试集缺失值百分比:")
missing_test_pct = (test_df.isnull().sum() / len(test_df)) * 100
missing_test_pct = missing_test_pct[missing_test_pct > 0].sort_values(ascending=False)
for col, pct in missing_test_pct.items():
    print(f"{col}: {pct:.2f}%")

print("\n" + "="*50)
print("缺失值分析完成！")

# 保存缺失值分析结果到markdown
with open('missing_values_analysis.md', 'w', encoding='utf-8') as f:
    f.write("# 二手车价格预测数据缺失值分析报告\n\n")
    f.write("## 1. 数据概览\n")
    f.write(f"- 训练集: {train_df.shape[0]} 行 x {train_df.shape[1]} 列\n")
    f.write(f"- 测试集: {test_df.shape[0]} 行 x {test_df.shape[1]} 列\n\n")
    
    f.write("## 2. 训练集缺失值统计\n")
    f.write("| 特征名 | 缺失数量 | 缺失比例 |\n")
    f.write("|--------|----------|----------|\n")
    for col, count in missing_train.items():
        pct = (count/len(train_df))*100
        f.write(f"| {col} | {count} | {pct:.2f}% |\n")
    
    f.write("\n## 3. 测试集缺失值统计\n")
    f.write("| 特征名 | 缺失数量 | 缺失比例 |\n")
    f.write("|--------|----------|----------|\n")
    for col, count in missing_test.items():
        pct = (count/len(test_df))*100
        f.write(f"| {col} | {count} | {pct:.2f}% |\n")
    
    f.write("\n## 4. 缺失值处理建议\n")
    f.write("- notRepairedDamage: 11-12%缺失，可考虑使用众数填充或新建'未知'类别\n")
    f.write("- v_14: 约9-10%缺失，可使用均值/中位数填充或直接删除该特征\n")
    f.write("- kilometer: 约3%缺失，可用均值或中位数填充\n")
    f.write("- power/gearbox: <1%缺失，可直接删除或使用均值填充\n")

print("缺失值分析结果已保存到 missing_values_analysis.md")