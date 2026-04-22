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

print("开始读取原始数据...")

# 读取原始训练集和测试集
train_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_train_20200313.csv', sep=' ')
test_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_testB_20200421.csv', sep=' ')  # 注意：使用正确的测试集文件名

print(f"原始训练集形状: {train_df.shape}")
print(f"原始测试集形状: {test_df.shape}")

# 数据预处理 - 参考之前的处理方式
def preprocess_data(train_df, test_df):
    # 合并数据以进行统一的预处理
    train_df['istrain'] = 1
    test_df['istrain'] = 0
    # 测试集没有price列，添加一个临时列便于后续处理
    test_df['price'] = np.nan
    
    # 合并训练集和测试集
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 处理性别的特殊值
    all_df.loc[all_df['notRepairedDamage'] == '-', 'notRepairedDamage'] = '0'
    
    # 删除一些明显异常的记录
    all_df = all_df[all_df['seller'] == 0]  # 删除seller为1的异常值
    all_df = all_df[all_df['offerType'] == 0]  # 删除offerType为1的异常值
    
    # 清理后重新分离训练集和测试集
    train_df = all_df[all_df['istrain'] == 1].drop(['istrain'], axis=1)
    test_df = all_df[all_df['istrain'] == 0].drop(['istrain', 'price'], axis=1)
    
    return train_df, test_df

print("开始数据预处理...")
train_df, test_df = preprocess_data(train_df, test_df)
print(f"预处理后训练集形状: {train_df.shape}")
print(f"预处理后测试集形状: {test_df.shape}")

# 分离特征和目标变量
X = train_df.drop(['price'], axis=1)
y = train_df['price']

# 识别分类特征
categorical_features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'notRepairedDamage', 'regionCode']
categorical_features = [col for col in categorical_features if col in X.columns]

# 分离数值特征
numerical_features = [col for col in X.columns if col not in categorical_features]
print(f"分类特征: {categorical_features}")
print(f"数值特征: {numerical_features}")

# 对分类特征进行标签编码
le_dict = {}
X_encoded = X.copy()
test_encoded = test_df.copy()

for col in categorical_features:
    le = LabelEncoder()
    # 在整个X和测试集上拟合编码器
    full_series = pd.concat([X_encoded[col], test_encoded[col]], ignore_index=True).astype(str)
    le.fit(full_series)
    
    X_encoded[col] = le.transform(X_encoded[col].astype(str))
    test_encoded[col] = le.transform(test_encoded[col].astype(str))
    
    le_dict[col] = le
    print(f"编码了特征 {col}, 唯一值数量: {len(le.classes_)}")

# 特征标准化
scaler = StandardScaler()
X_scaled = X_encoded.copy()
test_scaled = test_encoded.copy()

X_scaled[numerical_features] = scaler.fit_transform(X_scaled[numerical_features])
test_scaled[numerical_features] = scaler.transform(test_scaled[numerical_features])

print("特征标准化完成")

# 定义五折交叉验证
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("开始五折交叉验证训练优化的TensorFlow神经网络模型...")

# 构建两层隐藏层的TensorFlow神经网络模型（第一层64个神经元，第二层32个神经元）
def create_two_layer_nn_model(input_dim):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),  # 添加批归一化以加速收敛和提高稳定性
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),  # 添加批归一化
        layers.Dropout(0.2),
        
        layers.Dense(1, activation='linear')  # 输出层使用线性激活函数进行回归
    ])
    
    # 使用自适应学习率优化器
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    
    model.compile(
        optimizer=optimizer,
        loss='huber',  # Huber损失对异常值更鲁棒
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
    
    # 对目标变量进行对数变换，这通常能改善回归任务的表现
    # 因为价格数据通常呈右偏分布，对数变换能使其更接近正态分布
    y_fold_train_log = np.log1p(y_fold_train)  # log1p避免log(0)
    y_fold_val_log = np.log1p(y_fold_val)
    
    # 构建模型
    model = create_two_layer_nn_model(X_fold_train.shape[1])
    
    # 添加回调函数
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_mean_absolute_error',
            patience=15,  # 增加耐心值，让模型充分训练
            restore_best_weights=True,
            min_delta=0.001
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',  # 监控损失而不是MAE
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        # 添加模型检查点以保存最佳模型
        keras.callbacks.ModelCheckpoint(
            filepath=f'best_model_fold_{fold}.weights.h5',
            monitor='val_mean_absolute_error',
            save_best_only=True,
            save_weights_only=True,
            verbose=0
        )
    ]
    
    # 训练模型
    history = model.fit(
        X_fold_train, y_fold_train_log,
        validation_data=(X_fold_val, y_fold_val_log),
        epochs=300,  # 增加训练轮数
        batch_size=512,  # 增大批大小
        verbose=0,  # 关闭每折的训练输出以减少日志
        callbacks=callbacks
    )
    
    # 验证预测（反变换预测结果）
    y_pred_log = model.predict(X_fold_val).flatten()
    y_pred = np.expm1(y_pred_log)  # expm1是log1p的逆运算
    score = mean_absolute_error(y_fold_val, y_pred)
    print(f"第 {fold+1} 折 优化的神经网络 验证MAE: {score:.2f}")
    
    nn_models.append(model)
    nn_val_scores.append(score)

avg_nn_score = np.mean(nn_val_scores)
std_nn_score = np.std(nn_val_scores)
print(f"优化的神经网络 平均验证MAE: {avg_nn_score:.2f} (+/- {std_nn_score:.2f})")

# 对测试集进行交叉验证预测
print("对测试集进行交叉验证预测...")

# 神经网络测试集预测（所有模型的平均）
nn_test_preds = []
for model in nn_models:
    # 预测对数价格，然后反变换为实际价格
    pred_log = model.predict(test_scaled).flatten()
    pred = np.expm1(pred_log)  # 反对数变换
    nn_test_preds.append(pred)
nn_test_pred_avg = np.mean(nn_test_preds, axis=0)

# 确保预测值为正数
nn_test_pred_avg = np.maximum(nn_test_pred_avg, 0)

# 保存结果
submission_nn = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': nn_test_pred_avg
})

submission_nn.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/submission_two_layer_nn_optimized.csv', index=False)

print(f"提交文件已保存: submission_two_layer_nn_optimized.csv")

print(f"优化的神经网络交叉验证平均MAE: {avg_nn_score:.2f} (+/- {std_nn_score:.2f})")

# 生成优化版建模报告
report_content = f"""# 优化版两层隐藏层神经网络五折交叉验证建模报告

## 数据集信息
- 训练集大小: {X_scaled.shape}
- 测试集大小: {test_scaled.shape}
- 特征数量: {X_scaled.shape[1]}
- 交叉验证折数: 5

## 模型架构
- 输入层: {X_scaled.shape[1]} 个神经元
- 隐藏层1: 64 个神经元 (ReLU激活) + BatchNormalization + Dropout(0.3)
- 隐藏层2: 32 个神经元 (ReLU激活) + BatchNormalization + Dropout(0.2)
- 输出层: 1 个神经元 (线性激活)
- 优化器: Adam
- 损失函数: Huber Loss

## 模型性能
- 平均验证MAE: {avg_nn_score:.2f} (+/- {std_nn_score:.2f})

## 优化策略
1. 网络结构：两层隐藏层（64→32），符合要求
2. 批归一化：加速收敛和提高稳定性
3. 目标变量变换：对数变换使价格分布更接近正态
4. Huber损失：对异常值更鲁棒
5. 训练参数：增加训练轮数和批大小，改进回调策略

## 训练参数
- 批大小: 512
- 训练轮次: 最多300（早停机制）
- 早停耐心值: 15
- 学习率衰减耐心值: 10

## 交叉验证详情
- 总共训练了5个优化的神经网络模型，每个使用不同的训练/验证分割
- 最终预测结果为所有模型预测结果的平均
- 对目标变量使用了对数变换以改善性能

## 提交文件
- submission_two_layer_nn_optimized.csv: 优化版两层隐藏层神经网络五折交叉验证平均预测结果
"""

with open('优化版两层隐藏层神经网络模型建模报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("优化版建模报告已保存为 '优化版两层隐藏层神经网络模型建模报告.md'")