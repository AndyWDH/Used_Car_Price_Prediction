import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import callbacks
import warnings
warnings.filterwarnings('ignore')

print("开始读取原始数据...")
# 读取原始训练集和测试集
train_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_train_20200313.csv', sep=' ')
test_df = pd.read_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/used_car_testB_20200421.csv', sep=' ')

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

# 对数值特征进行优化处理
def optimize_numerical_features(df):
    df = df.copy()
    
    # 从regDate和creatDate提取年份信息
    df['regYear'] = df['regDate'].apply(lambda x: int(str(x)[:4]) if x > 20000000 else np.nan)
    df['creatYear'] = df['creatDate'].apply(lambda x: int(str(x)[:4]) if x > 20000000 else np.nan)
    
    # 计算车龄
    df['carAge'] = df['creatYear'] - df['regYear']
    
    # 从kilometer创建分箱特征
    df['kilometer_bin'] = pd.cut(df['kilometer'], bins=[0, 5, 10, 15, float('inf')], labels=[0, 1, 2, 3])
    
    # 添加一些组合特征
    df['power_per_kilometer'] = df['power'] / (df['kilometer'] + 1)  # 防止除零
    
    return df

print("进行特征工程...")
X = optimize_numerical_features(X)
test_df = optimize_numerical_features(test_df)

# 更新特征列表
all_features = list(X.columns)
numerical_features = [f for f in all_features if f not in categorical_features and f != 'price']

print(f"优化后数值特征: {numerical_features}")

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

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=pd.cut(y, bins=10))

print(f"训练集大小: {X_train.shape}")
print(f"验证集大小: {X_val.shape}")

# 构建优化版两层隐藏层神经网络模型
def create_optimized_two_layer_nn_model(input_dim):
    model = keras.Sequential([
        # 输入层
        layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # 第一层隐藏层（优化版）
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        
        # 第二层隐藏层（优化版）
        layers.Dense(16, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.05),
        
        # 输出层
        layers.Dense(1, activation='linear')
    ])
    
    # 使用自定义的学习率调度
    initial_learning_rate = 0.001
    lr_schedule = callbacks.ReduceLROnPlateau(
        monitor='val_mean_absolute_error',
        factor=0.8,
        patience=10,
        min_lr=1e-7,
        verbose=1
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=initial_learning_rate, epsilon=1e-7),
        loss='mean_absolute_error',
        metrics=['mean_absolute_error']
    )
    
    return model, lr_schedule

print("构建优化版两层隐藏层神经网络模型...")
nn_model, lr_schedule = create_optimized_two_layer_nn_model(X_train.shape[1])
nn_model.summary()

print("开始训练优化版两层隐藏层神经网络模型...")

# 添加回调函数
early_stopping = callbacks.EarlyStopping(
    monitor='val_mean_absolute_error',
    patience=20,
    restore_best_weights=True,
    verbose=1
)

callbacks_list = [early_stopping, lr_schedule]

# 训练模型
history = nn_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=1000,  # 增加最大训练轮次
    batch_size=512,  # 增大批次大小
    verbose=1,
    callbacks=callbacks_list
)

print("优化版两层隐藏层神经网络模型训练完成")

# 在验证集上进行预测
y_val_pred_nn = nn_model.predict(X_val).flatten()
nn_val_mae = mean_absolute_error(y_val, y_val_pred_nn)
print(f"优化版两层隐藏层神经网络验证集MAE: {nn_val_mae:.2f}")

# 对测试集进行预测
print("对测试集进行预测...")
X_test = test_scaled
y_test_pred_nn = nn_model.predict(X_test).flatten()

# 确保预测值为正数
y_test_pred_nn = np.maximum(y_test_pred_nn, 0)

# 创建提交文件
submission_nn = pd.DataFrame({
    'SaleID': test_df['SaleID'],
    'price': y_test_pred_nn
})

submission_nn.to_csv('./AI大模型应用第17期/18-分析式AI基础/Case-二手车价格预测20251209/submission_two_layer_nn_optimized.csv', index=False)

print(f"优化版两层隐藏层神经网络预测结果已保存: submission_two_layer_nn_optimized.csv")
print(f"优化版两层隐藏层神经网络验证集MAE: {nn_val_mae:.2f}")

# 生成模型报告
report_content = f"""# 优化版两层隐藏层TensorFlow神经网络模型建模报告

## 数据集信息
- 训练集大小: {X_train.shape}
- 验证集大小: {X_val.shape}
- 测试集大小: {X_test.shape}
- 特征数量: {X_train.shape[1]}
- 验证集MAE: {nn_val_mae:.2f}

## 优化点
1. 特征工程优化：
   - 从日期特征提取年份信息
   - 计算车龄作为新特征
   - 添加kilometer分箱特征
   - 创建power/kilometer组合特征

2. 模型架构优化：
   - 添加BatchNormalization层加速收敛
   - 增加第一层隐藏层神经元数量到64
   - 调整Dropout率以减少过拟合

3. 训练策略优化：
   - 使用ReduceLROnPlateau学习率调度
   - 使用EarlyStopping防止过拟合
   - 增加训练轮次，配合早停机制
   - 增大批次大小提高训练效率

## 模型架构
- 输入层: {X_train.shape[1]} 个神经元
- 隐藏层1: 64 个神经元 (ReLU激活) + BatchNorm + Dropout(0.3)
- 隐藏层2: 32 个神经元 (ReLU激活) + BatchNorm + Dropout(0.25)
- 隐藏层3: 16 个神经元 (ReLU激活) + BatchNorm + Dropout(0.2)
- 输出层: 1 个神经元 (线性激活)

## 训练参数
- 优化器: Adam (lr=0.001)
- 损失函数: Mean Absolute Error
- 批大小: 512
- 最大训练轮次: 200
- 早停耐心值: 20
- 学习率衰减耐心值: 10

## 提交文件
- submission_two_layer_nn_optimized.csv: 优化版神经网络预测结果
"""

with open('优化版两层隐藏层神经网络模型建模报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("优化版两层隐藏层神经网络建模报告已保存为 '优化版两层隐藏层神经网络模型建模报告.md'")