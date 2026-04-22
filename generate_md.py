import pandas as pd

# 读取数据集的前几行来了解字段结构
train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5, sep=' ')
test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5, sep=' ')

# 获取列名
train_columns = list(train_df.columns)
test_columns = list(test_df.columns)

# 创建Markdown内容
md_content = """# 二手车价格预测数据集字段说明

## 数据集概览
- 训练集文件：`used_car_train_20200313.csv`
- 测试集文件：`used_car_testB_20200421.csv`
- 分隔符：空格

## 训练集字段（31个字段）

| 序号 | 字段名 | 类型 | 说明 |
|------|--------|------|------|
| 1 | SaleID | int | 销售ID，唯一标识每辆车的销售记录 |
| 2 | name | int | 车辆名称编码（匿名化处理） |
| 3 | regDate | int | 注册日期，格式为YYYYMMDD |
| 4 | model | float | 车型编码（匿名化处理） |
| 5 | brand | float | 品牌编码（匿名化处理） |
| 6 | bodyType | float | 车身类型（如：轿车、SUV等，编码表示） |
| 7 | fuelType | float | 燃料类型（如：汽油、柴油、电动等，编码表示） |
| 8 | gearbox | float | 变速箱类型（如：手动、自动，编码表示） |
| 9 | power | float | 发动机功率（单位：马力或千瓦） |
| 10 | kilometer | float | 行驶里程（单位：万公里） |
| 11 | notRepairedDamage | float | 未修复的损伤情况 |
| 12 | regionCode | float | 地区代码，表示车辆销售地区 |
| 13 | seller | int | 销售商类型（如：个人、经销商，编码表示） |
| 14 | offerType | int | 报价类型 |
| 15 | creatDate | int | 创建日期，格式为YYYYMMDD |
| 16 | price | float | **目标变量**：二手车价格（单位：元） |
| 17 | v_0 | float | 匿名化特征0（经过脱敏处理的车辆属性） |
| 18 | v_1 | float | 匿名化特征1（经过脱敏处理的车辆属性） |
| 19 | v_2 | float | 匿名化特征2（经过脱敏处理的车辆属性） |
| 20 | v_3 | float | 匿名化特征3（经过脱敏处理的车辆属性） |
| 21 | v_4 | float | 匿名化特征4（经过脱敏处理的车辆属性） |
| 22 | v_5 | float | 匿名化特征5（经过脱敏处理的车辆属性） |
| 23 | v_6 | float | 匿名化特征6（经过脱敏处理的车辆属性） |
| 24 | v_7 | float | 匿名化特征7（经过脱敏处理的车辆属性） |
| 25 | v_8 | float | 匿名化特征8（经过脱敏处理的车辆属性） |
| 26 | v_9 | float | 匿名化特征9（经过脱敏处理的车辆属性） |
| 27 | v_10 | float | 匿名化特征10（经过脱敏处理的车辆属性） |
| 28 | v_11 | float | 匿名化特征11（经过脱敏处理的车辆属性） |
| 29 | v_12 | float | 匿名化特征12（经过脱敏处理的车辆属性） |
| 30 | v_13 | float | 匿名化特征13（经过脱敏处理的车辆属性） |
| 31 | v_14 | float | 匿名化特征14（经过脱敏处理的车辆属性） |

## 测试集字段（30个字段）

测试集包含除`price`外的全部30个字段，结构与训练集相同但缺少目标变量。

## 数据类型说明

- `int`：整数类型
- `float`：浮点数类型
- 匿名化字段（v_0至v_14）：这些字段经过脱敏处理，具体含义已匿名化

## 字段用途分析

1. **基本信息字段**：name, model, brand, bodyType, fuelType, gearbox
2. **时间字段**：regDate, creatDate
3. **性能指标**：power, kilometer
4. **地理信息**：regionCode
5. **业务字段**：seller, offerType, notRepairedDamage
6. **目标变量**：price（仅在训练集中存在）
7. **匿名化特征**：v_0至v_14（经过处理的特征，保留了预测能力但保护了隐私）

"""

# 写入Markdown文件
with open('data_dictionary.md', 'w', encoding='utf-8') as f:
    f.write(md_content)

print("字段含义已写入 data_dictionary.md 文件")