import pandas as pd

# 读取训练数据集
train_df = pd.read_csv('used_car_train_20200313.csv', sep=' ')

print("=== 'name' 字段重复值分析 ===")
print(f"总记录数: {len(train_df)}")
print(f"'name' 字段唯一值数量: {train_df['name'].nunique()}")

# 计算重复值统计
total_duplicates = len(train_df) - train_df['name'].nunique()
print(f"'name' 字段重复记录数量: {total_duplicates}")

# 查找重复的name值
duplicate_names = train_df['name'][train_df['name'].duplicated(keep=False)].value_counts()
print(f"重复name值的数量: {len(duplicate_names)}")

print(f"\n重复次数最多的前10个name值:")
print(duplicate_names.head(10))

# 分析重复name值的分布
duplicate_counts = train_df['name'].value_counts()
duplicated_values = duplicate_counts[duplicate_counts > 1]

print(f"\n重复情况分布:")
print(f"重复2次的name数量: {len(duplicated_values[duplicated_values == 2])}")
print(f"重复3次的name数量: {len(duplicated_values[duplicated_values == 3])}")
print(f"重复4次的name数量: {len(duplicated_values[duplicated_values == 4])}")
print(f"重复5次及以上的name数量: {len(duplicated_values[duplicated_values >= 5])}")

# 检查重复name值的其他字段是否相同
print(f"\n检查重复name值的其他字段:")
sample_duplicate = duplicate_names.index[0]  # 取一个重复的name值
duplicate_records = train_df[train_df['name'] == sample_duplicate]
print(f"\nname值为 {sample_duplicate} 的记录示例:")
print(duplicate_records)

# 统计重复name值在不同价格上的分布
print(f"\n重复name值与价格的关系分析:")
duplicate_name_prices = train_df[train_df['name'].duplicated(keep=False)].groupby('name')['price'].nunique()
print(f"重复name值中价格不同的数量分布:")
print(duplicate_name_prices.value_counts())

# 计算重复name值在价格上也相同的记录数量
same_price_duplicates = len(duplicate_name_prices[duplicate_name_prices == 1])
different_price_duplicates = len(duplicate_name_prices[duplicate_name_prices > 1])
print(f"\n重复name值但价格相同的情况: {same_price_duplicates} 个name值")
print(f"重复name值且价格不同的情况: {different_price_duplicates} 个name值")

# 保存name字段重复值分析报告
report_content = f"""# 'name' 字段重复值分析报告

## 基本统计
- 总记录数: {len(train_df)}
- 'name' 字段唯一值数量: {train_df['name'].nunique()}
- 'name' 字段重复记录数量: {total_duplicates}
- 重复name值的数量: {len(duplicate_names)}

## 重复情况分布
- 重复2次的name数量: {len(duplicated_values[duplicated_values == 2])}
- 重复3次的name数量: {len(duplicated_values[duplicated_values == 3])}
- 重复4次的name数量: {len(duplicated_values[duplicated_values == 4])}
- 重复5次及以上的name数量: {len(duplicated_values[duplicated_values >= 5])}

## 重复name值与价格的关系
- 重复name值但价格相同的情况: {same_price_duplicates} 个name值
- 重复name值且价格不同的情况: {different_price_duplicates} 个name值

## 重复次数最多的前10个name值
{duplicate_names.head(10).to_string()}

## 分析结论
1. 'name'字段存在重复值，这可能表示：
   - 相同的车辆名称被多次记录
   - 数据采集或录入过程中存在重复
   - 需要进一步分析重复记录的其他字段是否也相同

2. 如果重复的name值对应不同的价格，这可能表示：
   - 相同名称的车辆在不同时间有不同的价格
   - 数据存在错误或不一致
   - 需要根据其他特征来区分这些记录
"""

with open('name字段重复值分析报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print(f"\n详细分析报告已保存到 'name字段重复值分析报告.md' 文件中")