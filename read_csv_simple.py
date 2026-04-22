import pandas as pd

# 尝试使用不同的参数读取训练数据
print("尝试读取 used_car_train_20200313.csv 的前5行：")
try:
    # 首先尝试标准的CSV读取
    train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5)
    
    # 如果有不止一列，打印所有列
    if train_df.shape[1] > 1:
        print("成功读取，使用默认参数：")
        pd.set_option('display.max_columns', None)  # 显示所有列
        print(train_df.to_string())
        print(f"训练数据形状: {train_df.shape}")
    else:
        # 如果只有一列，可能是分隔符问题，尝试其他分隔符
        for sep in ['\t', ';', '|', ',']:
            try:
                train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5, sep=sep)
                if train_df.shape[1] > 1:
                    print(f"使用分隔符 '{sep}' 成功：")
                    pd.set_option('display.max_columns', None)
                    print(train_df.to_string())
                    print(f"训练数据形状: {train_df.shape}")
                    break
            except:
                continue
        else:
            print("无法识别分隔符，数据可能只有一列或格式特殊")
            
except Exception as e:
    print(f"读取训练数据时出错: {e}")

print("\n" + "="*100 + "\n")

# 尝试读取测试数据
print("尝试读取 used_car_testB_20200421.csv 的前5行：")
try:
    test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5)
    
    if test_df.shape[1] > 1:
        print("成功读取，使用默认参数：")
        pd.set_option('display.max_columns', None)
        print(test_df.to_string())
        print(f"测试数据形状: {test_df.shape}")
    else:
        for sep in ['\t', ';', '|', ',']:
            try:
                test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5, sep=sep)
                if test_df.shape[1] > 1:
                    print(f"使用分隔符 '{sep}' 成功：")
                    pd.set_option('display.max_columns', None)
                    print(test_df.to_string())
                    print(f"测试数据形状: {test_df.shape}")
                    break
            except:
                continue
        else:
            print("无法识别分隔符，数据可能只有一列或格式特殊")
            
except Exception as e:
    print(f"读取测试数据时出错: {e}")