import pandas as pd
import numpy as np

# 读取预测结果
submission_ensemble = pd.read_csv('submission_ensemble.csv')
submission_xgb = pd.read_csv('submission_xgb.csv')
submission_lgb = pd.read_csv('submission_lgb.csv')

print("当前统计信息:")
print(f"融合模型 - 最小值: {submission_ensemble['price'].min():.2f}, 最大值: {submission_ensemble['price'].max():.2f}, 均值: {submission_ensemble['price'].mean():.2f}")
print(f"XGBoost - 最小值: {submission_xgb['price'].min():.2f}, 最大值: {submission_xgb['price'].max():.2f}, 均值: {submission_xgb['price'].mean():.2f}")
print(f"LightGBM - 最小值: {submission_lgb['price'].min():.2f}, 最大值: {submission_lgb['price'].max():.2f}, 均值: {submission_lgb['price'].mean():.2f}")

# 将所有价格设置最小值为10
submission_ensemble['price'] = np.clip(submission_ensemble['price'], 10, None)
submission_xgb['price'] = np.clip(submission_xgb['price'], 10, None)
submission_lgb['price'] = np.clip(submission_lgb['price'], 10, None)

# 保存修正后的结果
submission_ensemble.to_csv('submission_ensemble_min10.csv', index=False)
submission_xgb.to_csv('submission_xgb_min10.csv', index=False)
submission_lgb.to_csv('submission_lgb_min10.csv', index=False)

print("\n修正后的统计信息 (最小值设置为10):")
print(f"融合模型 - 最小值: {submission_ensemble['price'].min():.2f}, 最大值: {submission_ensemble['price'].max():.2f}, 均值: {submission_ensemble['price'].mean():.2f}")
print(f"XGBoost - 最小值: {submission_xgb['price'].min():.2f}, 最大值: {submission_xgb['price'].max():.2f}, 均值: {submission_xgb['price'].mean():.2f}")
print(f"LightGBM - 最小值: {submission_lgb['price'].min():.2f}, 最大值: {submission_lgb['price'].max():.2f}, 均值: {submission_lgb['price'].mean():.2f}")

print("\n修正完成！")
print("- 融合模型结果 (最小值10): submission_ensemble_min10.csv")
print("- XGBoost结果 (最小值10): submission_xgb_min10.csv")
print("- LightGBM结果 (最小值10): submission_lgb_min10.csv")

# 检查修正情况
print(f"\n检查修正情况:")
print(f"融合模型中价格为10的数量: {sum(submission_ensemble['price'] == 10)}")
print(f"XGBoost中价格为10的数量: {sum(submission_xgb['price'] == 10)}")
print(f"LightGBM中价格为10的数量: {sum(submission_lgb['price'] == 10)}")