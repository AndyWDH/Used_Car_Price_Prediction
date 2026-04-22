import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("开始读取处理后的数据...")

# 读取处理后的数据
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

# 编码分类特征
le_dict = {}
for col in categorical_features:
    le = LabelEncoder()
    # 在整个X上拟合编码器以确保测试集值被正确处理
    le.fit(pd.concat([X[col], test_df[col]], ignore_index=True).astype(str))
    
    X[col] = le.transform(X[col].astype(str))
    test_df[col] = le.transform(test_df[col].astype(str))
    
    le_dict[col] = le
    print(f"编码了特征 {col}, 唯一值数量: {len(le.classes_)}")

print("分类特征编码完成")

# 定义五折交叉验证
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("开始五折交叉验证训练XGBoost模型...")

# XGBoost参数
xgb_params = {
    'objective': 'reg:squarederror',
    'max_depth': 12,
    'learning_rate': 0.03,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'reg_alpha': 1,
    'reg_lambda': 1,
    'random_state': 42,
    'eval_metric': 'mae'
}

# 存储每折的XGBoost模型和验证分数
xgb_models = []
xgb_val_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"正在训练第 {fold+1} 折 XGBoost...")
    
    X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
    y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # 准备DMatrix格式的数据
    dtrain = xgb.DMatrix(X_fold_train, label=y_fold_train)
    dval = xgb.DMatrix(X_fold_val, label=y_fold_val)
    
    # 训练XGBoost模型
    model = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=5000,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=50,
        verbose_eval=100
    )
    
    # 验证预测
    y_pred = model.predict(dval)
    score = mean_absolute_error(y_fold_val, y_pred)
    print(f"第 {fold+1} 折 XGBoost 验证MAE: {score:.2f}")
    
    xgb_models.append(model)
    xgb_val_scores.append(score)

avg_xgb_score = np.mean(xgb_val_scores)
std_xgb_score = np.std(xgb_val_scores)
print(f"XGBoost 平均验证MAE: {avg_xgb_score:.2f} (+/- {std_xgb_score:.2f})")

print("开始五折交叉验证训练LightGBM模型...")

# LightGBM参数
lgb_params = {
    'objective': 'regression',
    'max_depth': 12,
    'num_leaves': 120,
    'learning_rate': 0.03,
    'n_estimators': 5000,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 20,
    'reg_alpha': 1,
    'reg_lambda': 1,
    'random_state': 42,
    'metric': 'mae'
}

# 存储每折的LightGBM模型和验证分数
lgb_models = []
lgb_val_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"正在训练第 {fold+1} 折 LightGBM...")
    
    X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
    y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # 准备Dataset格式的数据
    lgb_train = lgb.Dataset(X_fold_train, label=y_fold_train)
    lgb_val = lgb.Dataset(X_fold_val, label=y_fold_val, reference=lgb_train)
    
    # 训练LightGBM模型
    model = lgb.train(
        lgb_params,
        lgb_train,
        valid_sets=[lgb_train, lgb_val],
        valid_names=['train', 'val'],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(100)]
    )
    
    # 验证预测
    y_pred = model.predict(X_fold_val)
    score = mean_absolute_error(y_fold_val, y_pred)
    print(f"第 {fold+1} 折 LightGBM 验证MAE: {score:.2f}")
    
    lgb_models.append(model)
    lgb_val_scores.append(score)

avg_lgb_score = np.mean(lgb_val_scores)
std_lgb_score = np.std(lgb_val_scores)
print(f"LightGBM 平均验证MAE: {avg_lgb_score:.2f} (+/- {std_lgb_score:.2f})")

# 计算模型融合权重（基于交叉验证平均表现）
xgb_weight = 1 / avg_xgb_score
lgb_weight = 1 / avg_lgb_score
total_weight = xgb_weight + lgb_weight

ensemble_weight_xgb = xgb_weight / total_weight
ensemble_weight_lgb = lgb_weight / total_weight

print(f"XGBoost权重: {ensemble_weight_xgb:.3f}")
print(f"LightGBM权重: {ensemble_weight_lgb:.3f}")

# 对测试集进行交叉验证预测
print("对测试集进行交叉验证预测...")

# XGBoost测试集预测（所有模型的平均）
dtest = xgb.DMatrix(test_df)
xgb_test_preds = []
for model in xgb_models:
    pred = model.predict(dtest)
    xgb_test_preds.append(pred)
xgb_test_pred_avg = np.mean(xgb_test_preds, axis=0)

# LightGBM测试集预测（所有模型的平均）
lgb_test_preds = []
for model in lgb_models:
    pred = model.predict(test_df)
    lgb_test_preds.append(pred)
lgb_test_pred_avg = np.mean(lgb_test_preds, axis=0)

# 最终融合预测
y_test_pred_ensemble = (ensemble_weight_xgb * xgb_test_pred_avg + 
                        ensemble_weight_lgb * lgb_test_pred_avg)

# 保存融合结果
submission_ensemble = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': y_test_pred_ensemble
})

# 确保price为正数
submission_ensemble['price'] = np.clip(submission_ensemble['price'], 0, None)

submission_ensemble.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/1submission_ensemble_cv5.csv', index=False)

# 分别保存单独模型的结果（使用平均预测）
submission_xgb = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': xgb_test_pred_avg
})
submission_xgb['price'] = np.clip(submission_xgb['price'], 0, None)
submission_xgb.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/1submission_xgb_cv5.csv', index=False)

submission_lgb = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': lgb_test_pred_avg
})
submission_lgb['price'] = np.clip(submission_lgb['price'], 0, None)
submission_lgb.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/1submission_lgb_cv5.csv', index=False)

print(f"提交文件已保存:")
print(f"- XGBoost交叉验证结果: submission_xgb_cv5.csv")
print(f"- LightGBM交叉验证结果: submission_lgb_cv5.csv") 
print(f"- 融合模型交叉验证结果: submission_ensemble_cv5.csv")

print(f"各模型交叉验证平均MAE:")
print(f"- XGBoost: {avg_xgb_score:.2f} (+/- {std_xgb_score:.2f})")
print(f"- LightGBM: {avg_lgb_score:.2f} (+/- {std_lgb_score:.2f})")

# 特征重要性分析（使用第一折的模型作为代表）
print("\nXGBoost Top 10 重要特征:")
xgb_feature_scores = xgb_models[0].get_score(importance_type='weight')
xgb_importance_df = pd.DataFrame(list(xgb_feature_scores.items()), columns=['feature', 'importance']).sort_values('importance', ascending=False)
print(xgb_importance_df.head(10))

print("\nLightGBM Top 10 重要特征:")
lgb_importance_df = pd.DataFrame({
    'feature': X.columns,
    'importance': lgb_models[0].feature_importance()
}).sort_values('importance', ascending=False)
print(lgb_importance_df.head(10))

# 生成建模报告
report_content = f"""# 五折交叉验证模型建模报告

## 数据集信息
- 训练集大小: {X.shape}
- 测试集大小: {test_df.shape}
- 特征数量: {X.shape[1]}
- 交叉验证折数: 5

## 模型性能
- XGBoost 平均验证MAE: {avg_xgb_score:.2f} (+/- {std_xgb_score:.2f})
- LightGBM 平均验证MAE: {avg_lgb_score:.2f} (+/- {std_lgb_score:.2f})

## 模型权重
- XGBoost权重: {ensemble_weight_xgb:.3f}
- LightGBM权重: {ensemble_weight_lgb:.3f}

## 融合策略
采用基于交叉验证平均MAE的加权融合策略:
- 权重计算公式: weight = 1 / 平均MAE
- 确保各模型权重非负且和为1

## 交叉验证详情
- 总共训练了5个XGBoost模型，每个使用不同的训练/验证分割
- 总共训练了5个LightGBM模型，每个使用不同的训练/验证分割
- 最终预测结果为所有模型预测结果的加权平均

## 提交文件
- submission_xgb_cv5.csv: XGBoost交叉验证平均预测结果
- submission_lgb_cv5.csv: LightGBM交叉验证平均预测结果
- submission_ensemble_cv5.csv: 加权融合交叉验证预测结果
"""

with open('五折交叉验证建模报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("\n建模报告已保存为 './AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/五折交叉验证建模报告.md'")