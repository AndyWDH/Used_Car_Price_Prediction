import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("读取训练数据...")
train_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_train_20200313.csv', sep=r'\s+', engine='python')

print("读取测试数据...")
test_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_testB_20200421.csv', sep=r'\s+', engine='python')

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

# 复制数据以便进行特征工程
train_fe = train_df.copy()
test_fe = test_df.copy()

print("开始特征工程...")

# 1. 时间特征工程
print("  1. 创建时间特征...")
# 从regDate和creatDate提取年月日
train_fe['regYear'] = (train_fe['regDate'] // 10000).astype(int)
train_fe['regMonth'] = (train_fe['regDate'] % 10000 // 100).astype(int)
train_fe['regDay'] = (train_fe['regDate'] % 100).astype(int)

train_fe['creatYear'] = (train_fe['creatDate'] // 10000).astype(int)
train_fe['creatMonth'] = (train_fe['creatDate'] % 10000 // 100).astype(int)

test_fe['regYear'] = (test_fe['regDate'] // 10000).astype(int)
test_fe['regMonth'] = (test_fe['regDate'] % 10000 // 100).astype(int)
test_fe['regDay'] = (test_fe['regDate'] % 100).astype(int)

test_fe['creatYear'] = (test_fe['creatDate'] // 10000).astype(int)
test_fe['creatMonth'] = (test_fe['creatDate'] % 10000 // 100).astype(int)

# 计算车龄（年）
train_fe['carAge'] = train_fe['creatYear'] - train_fe['regYear']
test_fe['carAge'] = test_fe['creatYear'] - test_fe['regYear']

# 注册季度
train_fe['regQuarter'] = np.ceil(train_fe['regMonth'] / 3).astype(int)
test_fe['regQuarter'] = np.ceil(test_fe['regMonth'] / 3).astype(int)

# 2. 车辆特征工程
print("  2. 创建车辆特征...")
# 功率/里程比
train_fe['power_kilometer_ratio'] = train_fe['power'] / (train_fe['kilometer'] + 1)  # 加1避免除零
test_fe['power_kilometer_ratio'] = test_fe['power'] / (test_fe['kilometer'] + 1)

# 品牌-车型组合特征
train_fe['brand_model'] = train_fe['brand'].astype(str) + '_' + train_fe['model'].astype(str)
test_fe['brand_model'] = test_fe['brand'].astype(str) + '_' + test_fe['model'].astype(str)

# 车况评分（处理notRepairedDamage）
train_fe['car_condition'] = train_fe['notRepairedDamage'].apply(lambda x: 0 if pd.isna(x) or x == 0 else 1)
test_fe['car_condition'] = test_fe['notRepairedDamage'].apply(lambda x: 0 if pd.isna(x) or x == 0 else 1)

# 车身-燃料组合
train_fe['body_fuel'] = train_fe['bodyType'].astype(str) + '_' + train_fe['fuelType'].astype(str)
test_fe['body_fuel'] = test_fe['bodyType'].astype(str) + '_' + test_fe['fuelType'].astype(str)

# 功率等级分类
train_fe['power_level'] = pd.cut(train_fe['power'], bins=[-np.inf, 50, 100, 150, 200, np.inf], labels=[0, 1, 2, 3, 4]).astype(float)
test_fe['power_level'] = pd.cut(test_fe['power'], bins=[-np.inf, 50, 100, 150, 200, np.inf], labels=[0, 1, 2, 3, 4]).astype(float)

# 3. 统计特征工程
print("  3. 创建统计特征...")
# 计算品牌均价（使用训练集计算，避免数据泄露）
brand_price_mean = train_fe.groupby('brand')['price'].mean()
brand_price_std = train_fe.groupby('brand')['price'].std()

train_fe['brand_avg_price'] = train_fe['brand'].map(brand_price_mean)
test_fe['brand_avg_price'] = test_fe['brand'].map(brand_price_mean)

train_fe['brand_std_price'] = train_fe['brand'].map(brand_price_std)
test_fe['brand_std_price'] = test_fe['brand'].map(brand_price_std)

# 车身类型均价
bodytype_price_mean = train_fe.groupby('bodyType')['price'].mean()
train_fe['bodytype_avg_price'] = train_fe['bodyType'].map(bodytype_price_mean)
test_fe['bodytype_avg_price'] = test_fe['bodyType'].map(bodytype_price_mean)

# 燃料类型均价
fueltype_price_mean = train_fe.groupby('fuelType')['price'].mean()
train_fe['fueltype_avg_price'] = train_fe['fuelType'].map(fueltype_price_mean)
test_fe['fueltype_avg_price'] = test_fe['fuelType'].map(fueltype_price_mean)

# 品牌-车型组合均价（仅对出现频次较高的组合）
brand_model_counts = train_fe['brand_model'].value_counts()
frequent_brand_models = brand_model_counts[brand_model_counts >= 10].index
train_fe['frequent_brand_model'] = train_fe['brand_model'].apply(lambda x: x if x in frequent_brand_models else 'other')

brand_model_price_mean = train_fe[train_fe['frequent_brand_model'] != 'other'].groupby('frequent_brand_model')['price'].mean()
train_fe['brand_model_avg_price'] = train_fe['frequent_brand_model'].map(brand_model_price_mean)
test_fe['brand_model_avg_price'] = test_fe['brand_model'].apply(lambda x: x if x in frequent_brand_models else 'other').map(brand_model_price_mean)

# 4. 异常值处理
print("  4. 处理异常值...")
# 对数值特征进行对数变换（如果值为正）
for col in ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3']:
    if col in train_fe.columns and col in test_fe.columns:
        # 只对正值进行对数变换
        train_fe[f'{col}_log'] = np.log1p(np.abs(train_fe[col]) * np.sign(train_fe[col]))  # 使用abs和sign处理负值
        test_fe[f'{col}_log'] = np.log1p(np.abs(test_fe[col]) * np.sign(test_fe[col]))

# 5. 缺失值指示器
print("  5. 创建缺失值指示器...")
for col in ['notRepairedDamage', 'power', 'kilometer', 'gearbox']:
    train_fe[f'{col}_missing'] = train_fe[col].isna().astype(int)
    test_fe[f'{col}_missing'] = test_fe[col].isna().astype(int)

# 6. 分类特征编码
print("  6. 编码分类特征...")
# 对高基数分类特征使用频率编码
for col in ['brand', 'model', 'regionCode']:
    if col in train_fe.columns:
        # 计算频率
        counts = pd.concat([train_fe[col], test_fe[col]]).value_counts()
        # 将频率映射到特征
        train_fe[f'{col}_freq'] = train_fe[col].map(counts)
        test_fe[f'{col}_freq'] = test_fe[col].map(counts)

# 7. 交互特征
print("  7. 创建交互特征...")
# 品牌-里程交互
train_fe['brand_kilometer'] = train_fe['brand'] * train_fe['kilometer']
test_fe['brand_kilometer'] = test_fe['brand'] * test_fe['kilometer']

# 年份-品牌交互
train_fe['year_brand'] = train_fe['regYear'] * train_fe['brand']
test_fe['year_brand'] = test_fe['regYear'] * test_fe['brand']

# 删除原始不需要的列
columns_to_remove = ['SaleID', 'name', 'regDate', 'regionCode', 'seller', 'offerType', 'creatDate']

# 准备特征数据
X_full = train_fe.drop(columns=columns_to_remove + ['price'], errors='ignore')
y_full = train_fe['price']
X_test = test_fe.drop(columns=columns_to_remove, errors='ignore')

print(f"特征工程后的特征数量: {X_full.shape[1]}")
print(f"训练样本数量: {X_full.shape[0]}")
print(f"测试样本数量: {X_test.shape[0]}")

# 检查缺失值并进行处理
print("处理特征工程后的缺失值...")
X_full = X_full.fillna(X_full.mean())  # 使用均值填充
X_test = X_test.fillna(X_full.mean())  # 使用训练集均值填充测试集

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_full, y_full, test_size=0.2, random_state=42)

print(f"训练集大小: {X_train.shape[0]}")
print(f"验证集大小: {X_val.shape[0]}")

# 创建DMatrix对象用于XGBoost训练
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)
dtest = xgb.DMatrix(X_test)

# 设置XGBoost参数
params = {
    'objective': 'reg:squarederror',
    'learning_rate': 0.1,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'eval_metric': 'mae',
    'reg_alpha': 0.1,  # L1正则化
    'reg_lambda': 1.0   # L2正则化
}

# 训练模型并使用验证集监控性能
print("训练XGBoost模型并监控验证集性能...")

num_rounds = 100
model = xgb.train(
    params,
    dtrain,
    num_rounds,
    evals=[(dtrain, 'train'), (dval, 'val')],  # 同时监控训练集和验证集
    verbose_eval=True  # 显示训练过程中的评估结果
)

# 预测验证集以计算最终MAE
val_pred = model.predict(dval)
test_pred = model.predict(dtest)

val_mae = mean_absolute_error(y_val, val_pred)

print(f"\n最终验证集 MAE: {val_mae:.2f}")

# 准备输出DataFrame
output_df = pd.DataFrame({
    'SaleID': test_fe['SaleID'],  # 从处理后的测试集中获取SaleID
    'price': test_pred
})

# 保存为CSV文件
output_csv_path = 'xgb_used_car_sample_submit_fe.csv'
output_df.to_csv(output_csv_path, index=False)

print(f"\n预测结果已保存到 {output_csv_path}")
print(f"输出文件形状: {output_df.shape}")
print("\n前5行预测结果:")
print(output_df.head())

print("\n预测结果统计:")
print(output_df['price'].describe())

# 显示XGBoost的特征重要性
print("\n特征重要性（Top 15）:")
importance = model.get_score(importance_type='weight')
importance_df = pd.DataFrame({
    'feature': list(importance.keys()),
    'importance': list(importance.values())
}).sort_values('importance', ascending=False)

print(importance_df.head(15))

print("\n特征工程完成！")