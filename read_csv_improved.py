import pandas as pd

# 读取训练数据的前5行 - 尝试不同分隔符
print("used_car_train_20200313.csv 的前5行数据：")
try:
    # 尝试常见的分隔符
    for sep in [',', '\t', ';', '|']:
        try:
            train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5, sep=sep)
            if train_df.shape[1] > 1:  # 如果列数大于1，说明分隔符正确
                print(f"使用分隔符: '{sep}'")
                print(train_df.to_string())
                print(f"训练数据形状: {train_df.shape}")
                break
        except:
            continue
    print("\n" + "="*100 + "\n")
except Exception as e:
    print(f"读取训练数据时出错: {e}")

# 读取测试数据的前5行
print("used_car_testB_20200421.csv 的前5行数据：")
try:
    for sep in [',', '\t', ';', '|']:
        try:
            test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5, sep=sep)
            if test_df.shape[1] > 1:  # 如果列数大于1，说明分隔符正确
                print(f"使用分隔符: '{sep}'")
                print(test_df.to_string())
                print(f"测试数据形状: {test_df.shape}")
                break
        except:
            continue
except Exception as e:
    print(f"读取测试数据时出错: {e}")