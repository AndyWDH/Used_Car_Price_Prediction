import pandas as pd

# 读取训练数据集的前5行
print("=== used_car_train_20200313.csv 前5行 ===")
train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5, sep=' ')
print(train_df.head())
print(f"训练数据集列数: {len(train_df.columns)}")
print(f"训练数据集列名: {list(train_df.columns)}")
print()

# 读取测试数据集的前5行
print("=== used_car_testB_20200421.csv 前5行 ===")
test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5, sep=' ')
print(test_df.head())
print(f"测试数据集列数: {len(test_df.columns)}")
print(f"测试数据集列名: {list(test_df.columns)}")