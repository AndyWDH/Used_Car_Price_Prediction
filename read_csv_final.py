import pandas as pd

# 正确读取并显示CSV文件的前5行
print("used_car_train_20200313.csv 的前5行数据：")
# 读取整个头部以正确解析列
train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5)

# 设置pandas选项以显示所有列
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

print(train_df)
print(f"训练数据形状: {train_df.shape}")
print(f"列名: {list(train_df.columns)}")
print()

print("="*100)
print()

print("used_car_testB_20200421.csv 的前5行数据：")
test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5)

print(test_df)
print(f"测试数据形状: {test_df.shape}")
print(f"列名: {list(test_df.columns)}")