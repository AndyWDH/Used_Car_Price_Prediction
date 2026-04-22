import pandas as pd

print("used_car_train_20200313.csv 的前5行数据（强制使用逗号分隔符）：")
# 强制使用逗号作为分隔符
train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5, sep=',')

# 设置pandas选项以显示所有列
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

print(train_df.to_string())
print(f"训练数据形状: {train_df.shape}")
print(f"列数: {len(train_df.columns)}")
print()

print("="*150)
print()

print("used_car_testB_20200421.csv 的前5行数据（强制使用逗号分隔符）：")
test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5, sep=',')

print(test_df.to_string())
print(f"测试数据形状: {test_df.shape}")
print(f"列数: {len(test_df.columns)}")