import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=== 二手车价格预测项目 ===")

# 1. 读取处理后的数据
print("开始读取处理后的数据...")
train_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_train_processed.csv', sep=' ')
test_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_testB_processed.csv', sep=' ')

print(f"训练集形状: {train_df.shape}")
print(f"测试集形状: {test_df.shape}")

# 分离特征和目标变量
X = train_df.drop(['price'], axis=1)
if 'log_price' in X.columns:
    X = X.drop(['log_price'], axis=1)  # 去掉对数价格，使用原始价格
y = train_df['price']

# 识别分类特征
categorical_features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'notRepairedDamage', 'regionCode']
categorical_features = [col for col in categorical_features if col in X.columns]

print(f"分类特征: {categorical_features}")
print(f"连续特征数量: {len(X.columns) - len(categorical_features)}")

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"训练集大小: {X_train.shape}")
print(f"验证集大小: {X_val.shape}")

# 编码分类特征
le_dict = {}
for col in categorical_features:
    le = LabelEncoder()
    # 在整个X上拟合编码器以确保测试集值被正确处理
    le.fit(pd.concat([X_train[col], X_val[col], test_df[col]], ignore_index=True).astype(str))
    
    X_train[col] = le.transform(X_train[col].astype(str))
    X_val[col] = le.transform(X_val[col].astype(str))
    test_df[col] = le.transform(test_df[col].astype(str))
    
    le_dict[col] = le
    print(f"编码了特征 {col}, 唯一值数量: {len(le.classes_)}")

print("分类特征编码完成")

# 2. 准备DMatrix格式的数据 (XGBoost专用)
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)

print("开始训练XGBoost模型...")

# XGBoost参数
xgb_params = {
    'objective': 'reg:squarederror',
    'max_depth': 12,
    'learning_rate': 0.01,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'reg_alpha': 1,
    'reg_lambda': 1,
    'random_state': 42,
    'eval_metric': 'mae'
}

# 训练XGBoost模型
xgb_model = xgb.train(
    xgb_params,
    dtrain,
    num_boost_round=10000,
    evals=[(dtrain, 'train'), (dval, 'val')],
    early_stopping_rounds=50,
    verbose_eval=20
)

print("XGBoost模型训练完成")

# 预测XGBoost
y_val_pred_xgb = xgb_model.predict(dval)
xgb_val_mae = mean_absolute_error(y_val, y_val_pred_xgb)
print(f"XGBoost验证集MAE: {xgb_val_mae:.2f}")

print("开始训练LightGBM模型...")

# 准备Dataset格式的数据 (LightGBM专用)
lgb_train = lgb.Dataset(X_train, label=y_train)
lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

# LightGBM参数
lgb_params = {
    'objective': 'regression',
    'max_depth': 12,
    'num_leaves': 120,
    'learning_rate': 0.01,
    'n_estimators': 10000,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 20,
    'reg_alpha': 1,
    'reg_lambda': 1,
    'random_state': 42,
    'metric': 'mae'
}

# 训练LightGBM模型
lgb_model = lgb.train(
    lgb_params,
    lgb_train,
    valid_sets=[lgb_train, lgb_val],
    valid_names=['train', 'val'],
    callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(50)]
)

print("LightGBM模型训练完成")

# 预测LightGBM
y_val_pred_lgb = lgb_model.predict(X_val)
lgb_val_mae = mean_absolute_error(y_val, y_val_pred_lgb)
print(f"LightGBM验证集MAE: {lgb_val_mae:.2f}")

# 3. 模型融合预测
# 计算权重（MAE越小，权重越高）
xgb_weight = 1 / xgb_val_mae
lgb_weight = 1 / lgb_val_mae
total_weight = xgb_weight + lgb_weight

ensemble_weight_xgb = xgb_weight / total_weight
ensemble_weight_lgb = lgb_weight / total_weight

print(f"XGBoost权重: {ensemble_weight_xgb:.3f}")
print(f"LightGBM权重: {ensemble_weight_lgb:.3f}")

# 验证集上的融合预测
y_val_pred_ensemble = (ensemble_weight_xgb * y_val_pred_xgb + 
                       ensemble_weight_lgb * y_val_pred_lgb)

ensemble_val_mae = mean_absolute_error(y_val, y_val_pred_ensemble)
print(f"融合模型验证集MAE: {ensemble_val_mae:.2f}")

# 4. 对测试集进行预测
X_test = test_df  # 定义测试集特征
dtest = xgb.DMatrix(X_test)
y_test_pred_xgb = xgb_model.predict(dtest)
y_test_pred_lgb = lgb_model.predict(X_test)
y_test_pred_ensemble = (ensemble_weight_xgb * y_test_pred_xgb + 
                        ensemble_weight_lgb * y_test_pred_lgb)

# 5. 修正预测结果，确保价格大于0
print("\n=== 预测结果修正 ===")

# 将所有价格设置最小值为10（确保业务合理性）
y_test_pred_ensemble = np.clip(y_test_pred_ensemble, 10, None)
y_test_pred_xgb = np.clip(y_test_pred_xgb, 10, None)
y_test_pred_lgb = np.clip(y_test_pred_lgb, 10, None)

print(f"融合模型预测价格范围: {y_test_pred_ensemble.min():.2f} - {y_test_pred_ensemble.max():.2f}")
print(f"XGBoost预测价格范围: {y_test_pred_xgb.min():.2f} - {y_test_pred_xgb.max():.2f}")
print(f"LightGBM预测价格范围: {y_test_pred_lgb.min():.2f} - {y_test_pred_lgb.max():.2f}")

# 6. 保存最终结果
print("\n=== 保存最终结果 ===")

# 融合模型结果
submission_ensemble = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': y_test_pred_ensemble
})
submission_ensemble.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/submission_ensemble_final.csv', index=False)

# XGBoost单独结果
submission_xgb = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': y_test_pred_xgb
})
submission_xgb.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/submission_xgb_final.csv', index=False)

# LightGBM单独结果
submission_lgb = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': y_test_pred_lgb
})
submission_lgb.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/submission_lgb_final.csv', index=False)

print("提交文件已保存:")
print(f"- 融合模型结果: submission_ensemble_final.csv (价格最小值为10)")
print(f"- XGBoost结果: submission_xgb_final.csv (价格最小值为10)")
print(f"- LightGBM结果: submission_lgb_final.csv (价格最小值为10)")

print(f"\n各模型验证集MAE:")
print(f"- XGBoost: {xgb_val_mae:.2f}")
print(f"- LightGBM: {lgb_val_mae:.2f}")
print(f"- 融合模型: {ensemble_val_mae:.2f}")

# 特征重要性分析
print("\nXGBoost Top 10 重要特征:")
xgb_feature_scores = xgb_model.get_score(importance_type='weight')
xgb_importance_df = pd.DataFrame(list(xgb_feature_scores.items()), columns=['feature', 'importance']).sort_values('importance', ascending=False)
print(xgb_importance_df.head(10))

print("\nLightGBM Top 10 重要特征:")
lgb_importance_df = pd.DataFrame({
    'feature': X_train.columns,
    'importance': lgb_model.feature_importance()
}).sort_values('importance', ascending=False)
print(lgb_importance_df.head(10))

# 生成建模报告
report_content = f"""# 模型建模报告

## 数据集信息
- 训练集大小: {X_train.shape}
- 验证集大小: {X_val.shape}
- 测试集大小: {X_test.shape}
- 特征数量: {X_train.shape[1]}

## 模型性能
- XGBoost验证集MAE: {xgb_val_mae:.2f}
- LightGBM验证集MAE: {lgb_val_mae:.2f}
- 融合模型验证集MAE: {ensemble_val_mae:.2f}

## 模型权重
- XGBoost权重: {ensemble_weight_xgb:.3f}
- LightGBM权重: {ensemble_weight_lgb:.3f}

## 融合策略
采用基于验证集MAE的加权融合策略:
- 权重计算公式: weight = 1 / MAE
- 确保各模型权重非负且和为1

## 预测结果修正
- 所有预测价格均已修正为最小值10，确保符合业务场景

## 提交文件
- submission_xgb_final.csv: XGBoost单独预测结果（价格最小值为10）
- submission_lgb_final.csv: LightGBM单独预测结果（价格最小值为10）
- submission_ensemble_final.csv: 加权融合预测结果（价格最小值为10）
"""

with open('最终模型建模报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("\n建模报告已保存为 '最终模型建模报告.md'")
print("\n=== 项目完成 ===")