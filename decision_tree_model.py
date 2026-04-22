import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("读取训练数据...")
train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', engine='python')

print("读取测试数据...")
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', engine='python')

print(f"训练数据形状: {train_df.shape}")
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

print("数据类型转换完成")

# 定义要移除的列
columns_to_remove = ['SaleID', 'name', 'regDate', 'regionCode', 'seller', 'offerType', 'creatDate']

# 准备训练数据
X_train = train_df.drop(columns=columns_to_remove + ['price'], errors='ignore')
y_train = train_df['price']

# 准备测试数据
X_test = test_df.drop(columns=columns_to_remove, errors='ignore')

print(f"用于训练的特征数量: {X_train.shape[1]}")
print(f"训练样本数量: {X_train.shape[0]}")
print(f"测试样本数量: {X_test.shape[0]}")

# 检查缺失值并进行处理
print("处理训练集缺失值...")
X_train = X_train.fillna(X_train.mean())  # 使用均值填充
print("处理测试集缺失值...")
X_test = X_test.fillna(X_train.mean())  # 使用训练集均值填充测试集

# 创建决策树模型
print("创建决策树模型...")
dt_model = DecisionTreeRegressor(
    random_state=42,
    max_depth=20,  # 限制深度以防止过拟合
    min_samples_split=10,  # 最小分割样本数
    min_samples_leaf=5     # 叶节点最小样本数
)

# 训练模型
print("训练模型...")
dt_model.fit(X_train, y_train)

# 预测
print("进行预测...")
y_pred = dt_model.predict(X_test)

# 准备输出DataFrame
output_df = pd.DataFrame({
    'SaleID': test_df['SaleID'],  # 从测试集中获取SaleID
    'price': y_pred
})

# 保存为CSV文件
output_csv_path = 'used_car_sample_submit.csv'
output_df.to_csv(output_csv_path, index=False)

print(f"预测结果已保存到 {output_csv_path}")
print(f"输出文件形状: {output_df.shape}")
print("\n前5行预测结果:")
print(output_df.head())

print("\n预测结果统计:")
print(output_df['price'].describe())