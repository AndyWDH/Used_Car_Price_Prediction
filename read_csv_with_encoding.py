import pandas as pd
import chardet

def detect_encoding(file_path):
    """检测文件编码"""
    with open(file_path, 'rb') as file:
        raw_data = file.read(10000)  # 读取前10000字节进行编码检测
        result = chardet.detect(raw_data)
        return result['encoding']

# 检测并读取训练数据
print("检测 used_car_train_20200313.csv 编码...")
encoding1 = detect_encoding('used_car_train_20200313.csv')
print(f"检测到编码: {encoding1}")

print("used_car_train_20200313.csv 的前5行数据：")
try:
    train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5, encoding=encoding1)
    print("使用默认分隔符(逗号)读取:")
    print(train_df.to_string())
    print(f"训练数据形状: {train_df.shape}")
except Exception as e:
    print(f"读取训练数据时出错: {e}")

print("\n" + "="*100 + "\n")

# 检测并读取测试数据
print("检测 used_car_testB_20200421.csv 编码...")
encoding2 = detect_encoding('used_car_testB_20200421.csv')
print(f"检测到编码: {encoding2}")

print("used_car_testB_20200421.csv 的前5行数据：")
try:
    test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5, encoding=encoding2)
    print("使用默认分隔符(逗号)读取:")
    print(test_df.to_string())
    print(f"测试数据形状: {test_df.shape}")
except Exception as e:
    print(f"读取测试数据时出错: {e}")