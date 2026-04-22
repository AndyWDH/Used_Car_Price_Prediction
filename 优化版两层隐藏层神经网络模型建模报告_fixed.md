# 优化版两层隐藏层TensorFlow神经网络模型建模报告

## 数据集信息
- 训练集大小: (119999, 30)
- 验证集大小: (30000, 30)
- 测试集大小: (50000, 30)
- 特征数量: 30

## 模型架构
- 输入层: 30 个神经元
- 隐藏层1: 64 个神经元 (ReLU激活) + BatchNormalization + Dropout(0.3)
- 隐藏层2: 32 个神经元 (ReLU激活) + BatchNormalization + Dropout(0.25)
- 输出层: 1 个神经元 (线性激活)

## 模型性能
- 优化版两层隐藏层神经网络验证集MAE: 851.45

## 训练参数
- 优化器: Adam (lr=0.001)
- 损失函数: Mean Absolute Error
- 批大小: 256
- 训练轮次: 100
- 早停耐心值: 15
- 学习率衰减耐心值: 8

## 优化点
- 使用BatchNormalization加速收敛
- 适当调整Dropout率防止过拟合
- 学习率衰减策略
- 早停机制防止过拟合

## 提交文件
- submission_two_layer_nn_optimized_fixed.csv: 优化版神经网络预测结果
