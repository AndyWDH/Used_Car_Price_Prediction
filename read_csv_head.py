import pandas as pd

# 读取训练数据的前5行
print("used_car_train_20200313.csv 的前5行数据：")
train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5)
print(train_df)
print(f"训练数据形状: {train_df.shape}")
print("\n" + "="*50 + "\n")

# 读取测试数据的前5行
print("used_car_testB_20200421.csv 的前5行数据：")
test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5)
print(test_df)
print(f"测试数据形状: {test_df.shape}")