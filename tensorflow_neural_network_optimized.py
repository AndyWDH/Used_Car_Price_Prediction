import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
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

# 特征标准化
scaler = StandardScaler()
X_scaled = X.copy()
test_scaled = test_df.copy()

# 仅对数值特征进行标准化
numerical_features = [col for col in X.columns if col not in categorical_features]
X_scaled[numerical_features] = scaler.fit_transform(X_scaled[numerical_features])
test_scaled[numerical_features] = scaler.transform(test_scaled[numerical_features])

print("特征标准化完成")

# 定义五折交叉验证
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("开始五折交叉验证训练优化的TensorFlow神经网络模型...")

# 构建更复杂的TensorFlow神经网络模型
def create_optimized_nn_model(input_dim):
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.2),
        
        layers.Dense(1, activation='linear')  # 输出层使用线性激活函数进行回归
    ])
    
    # 使用学习率调度器
    initial_learning_rate = 0.001
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate,
        decay_steps=1000,
        decay_rate=0.96,
        staircase=True
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss='mean_absolute_error',
        metrics=['mean_absolute_error']
    )
    
    return model

# 存储每折的模型和验证分数
nn_models = []
nn_val_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_scaled)):
    print(f"正在训练第 {fold+1} 折 优化的神经网络...")
    
    X_fold_train, X_fold_val = X_scaled.iloc[train_idx], X_scaled.iloc[val_idx]
    y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # 对目标变量进行标准化（有助于改善训练）
    y_scaler = StandardScaler()
    y_fold_train_scaled = y_scaler.fit_transform(y_fold_train.values.reshape(-1, 1)).flatten()
    y_fold_val_scaled = y_scaler.transform(y_fold_val.values.reshape(-1, 1)).flatten()
    
    # 构建模型
    model = create_optimized_nn_model(X_fold_train.shape[1])
    
    # 添加回调函数
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_mean_absolute_error',
            patience=20,
            restore_best_weights=True,
            min_delta=0.01
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_mean_absolute_error',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # 训练模型
    history = model.fit(
        X_fold_train, y_fold_train_scaled,
        validation_data=(X_fold_val, y_fold_val_scaled),
        epochs=200,  # 增加训练轮数
        batch_size=512,  # 增大批大小
        verbose=0,  # 关闭每折的训练输出以减少日志
        callbacks=callbacks
    )
    
    # 验证预测（反标准化预测结果）
    y_pred_scaled = model.predict(X_fold_val).flatten()
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    score = mean_absolute_error(y_fold_val, y_pred)
    print(f"第 {fold+1} 折 优化的神经网络 验证MAE: {score:.2f}")
    
    # 将反标准化函数存储到模型对象中
    model.y_scaler = y_scaler  # 自定义属性保存缩放器
    
    nn_models.append(model)
    nn_val_scores.append(score)

avg_nn_score = np.mean(nn_val_scores)
std_nn_score = np.std(nn_val_scores)
print(f"优化的神经网络 平均验证MAE: {avg_nn_score:.2f} (+/- {std_nn_score:.2f})")

# 对测试集进行交叉验证预测
print("对测试集进行交叉验证预测...")

# 神经网络测试集预测（所有模型的平均）
nn_test_preds = []
for i, model in enumerate(nn_models):
    # 使用对应折的y_scaler进行反标准化
    y_scaler = model.y_scaler  # 获取之前保存的缩放器
    pred_scaled = model.predict(test_scaled).flatten()
    pred = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    nn_test_preds.append(pred)
nn_test_pred_avg = np.mean(nn_test_preds, axis=0)

# 确保预测值为正数
nn_test_pred_avg = np.maximum(nn_test_pred_avg, 0)

# 保存结果
submission_nn = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': nn_test_pred_avg
})

submission_nn.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/submission_nn_optimized_cv5.csv', index=False)

print(f"提交文件已保存: submission_nn_optimized_cv5.csv")

print(f"优化的神经网络交叉验证平均MAE: {avg_nn_score:.2f} (+/- {std_nn_score:.2f})")

# 生成优化版建模报告
report_content = f"""# 优化版TensorFlow神经网络五折交叉验证建模报告

## 数据集信息
- 训练集大小: {X_scaled.shape}
- 测试集大小: {test_scaled.shape}
- 特征数量: {X_scaled.shape[1]}
- 交叉验证折数: 5

## 模型架构
- 输入层: {X_scaled.shape[1]} 个神经元
- 隐藏层1: 128 个神经元 (ReLU激活) + BatchNormalization + Dropout(0.3)
- 隐藏层2: 64 个神经元 (ReLU激活) + BatchNormalization + Dropout(0.3)
- 隐藏层3: 32 个神经元 (ReLU激活) + BatchNormalization + Dropout(0.2)
- 隐藏层4: 16 个神经元 (ReLU激活) + Dropout(0.2)
- 输出层: 1 个神经元 (线性激活)
- 优化器: Adam (带学习率调度)
- 损失函数: Mean Absolute Error

## 模型性能
- 平均验证MAE: {avg_nn_score:.2f} (+/- {std_nn_score:.2f})

## 优化策略
1. 增加网络深度和宽度（更多层和神经元）
2. 添加BatchNormalization提升训练稳定性
3. 使用学习率调度器动态调整学习率
4. 对目标变量进行标准化
5. 增加训练轮数和批大小
6. 更好的早停和学习率衰减策略

## 训练参数
- 批大小: 512
- 训练轮次: 最多200（早停机制）
- 早停耐心值: 20
- 学习率衰减耐心值: 10

## 交叉验证详情
- 总共训练了5个优化的神经网络模型，每个使用不同的训练/验证分割
- 最终预测结果为所有模型预测结果的平均
- 每个模型使用其对应的y_scaler进行反标准化

## 提交文件
- submission_nn_optimized_cv5.csv: 优化版神经网络五折交叉验证平均预测结果
"""

with open('优化版神经网络模型建模报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("优化版建模报告已保存为 '优化版神经网络模型建模报告.md'")