import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import xgboost as xgb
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

# 准备完整的训练数据
X_full = train_df.drop(columns=columns_to_remove + ['price'], errors='ignore')
y_full = train_df['price']

# 准备测试数据
X_test = test_df.drop(columns=columns_to_remove, errors='ignore')

print(f"用于训练的特征数量: {X_full.shape[1]}")
print(f"训练样本数量: {X_full.shape[0]}")
print(f"测试样本数量: {X_test.shape[0]}")

# 检查缺失值并进行处理
print("处理训练集缺失值...")
X_full = X_full.fillna(X_full.mean())  # 使用均值填充
print("处理测试集缺失值...")
X_test = X_test.fillna(X_full.mean())  # 使用训练集均值填充测试集

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_full, y_full, test_size=0.2, random_state=42)

print(f"训练集大小: {X_train.shape[0]}")
print(f"验证集大小: {X_val.shape[0]}")

# 创建XGBoost回归器
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

# 训练模型并使用验证集监控性能
print("训练XGBoost模型并监控验证集性能...")

# 定义评估回调函数以显示验证集MAE
eval_set = [(X_train, y_train), (X_val, y_val)]
xgb_model.fit(
    X_train, y_train,
    eval_set=eval_set,
    eval_metric='mae',  # 使用MAE作为评估指标
    verbose=True  # 显示训练过程中的评估结果
)

# 显示最终的验证结果
train_pred = xgb_model.predict(X_train)
val_pred = xgb_model.predict(X_val)

train_mae = mean_absolute_error(y_train, train_pred)
val_mae = mean_absolute_error(y_val, val_pred)

print(f"\n最终结果:")
print(f"训练集 MAE: {train_mae:.2f}")
print(f"验证集 MAE: {val_mae:.2f}")

# 对测试集进行预测
print("\n对测试集进行预测...")
y_test_pred = xgb_model.predict(X_test)

# 准备输出DataFrame
output_df = pd.DataFrame({
    'SaleID': test_df['SaleID'],  # 从测试集中获取SaleID
    'price': y_test_pred
})

# 保存为CSV文件
output_csv_path = 'xgb_used_car_sample_submit.csv'
output_df.to_csv(output_csv_path, index=False)

print(f"\n预测结果已保存到 {output_csv_path}")
print(f"输出文件形状: {output_df.shape}")
print("\n前5行预测结果:")
print(output_df.head())

print("\n预测结果统计:")
print(output_df['price'].describe())

# 显示XGBoost的特征重要性
print("\n特征重要性（Top 10）:")
feature_importance = xgb_model.feature_importances_
feature_names = X_train.columns
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': feature_importance
}).sort_values('importance', ascending=False)

print(importance_df.head(10))