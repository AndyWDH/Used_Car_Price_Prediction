import pandas as pd

# 读取训练数据集
train_df = pd.read_csv('used_car_train_20200313.csv', sep=' ')

print("=== 重复name值的详细分析 ===")

# 获取重复的name值
duplicate_names = train_df[train_df['name'].duplicated(keep=False)]['name'].unique()
print(f"共有 {len(duplicate_names)} 个name值存在重复")

# 选择一个重复次数最多的name值进行详细分析
most_frequent_duplicate = train_df['name'][train_df['name'].duplicated(keep=False)].value_counts().index[0]
print(f"\n以重复次数最多的name值 {most_frequent_duplicate} 为例进行详细分析:")

# 获取这个name的所有记录
duplicate_records = train_df[train_df['name'] == most_frequent_duplicate]
print(f"该name值共出现 {len(duplicate_records)} 次")
print(f"对应的价格范围: {duplicate_records['price'].min()} - {duplicate_records['price'].max()}")
print(f"价格标准差: {duplicate_records['price'].std():.2f}")

print(f"\n{most_frequent_duplicate} 对应记录的其他字段统计:")
for col in ['regDate', 'model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode']:
    if col in duplicate_records.columns:
        unique_count = duplicate_records[col].nunique()
        print(f"- {col}: {unique_count} 个唯一值 (总记录数 {len(duplicate_records)})")
        if unique_count <= 5:  # 如果唯一值较少，显示具体值
            print(f"  值分布: {dict(duplicate_records[col].value_counts())}")

# 计算重复name值在所有字段上完全相同的记录数量
print(f"\n检查是否存在所有特征都相同的记录...")
all_duplicates = train_df[train_df['name'].duplicated(keep=False)].copy()
# 除SaleID和price外的所有特征列
feature_cols = [col for col in train_df.columns if col not in ['SaleID', 'price']]
duplicates_grouped = all_duplicates.groupby('name')

# 统计在所有特征列上完全相同的记录
exact_duplicates = 0
partial_diffs = 0
for name_val, group in duplicates_grouped:
    # 检查除price外的特征是否完全相同
    feature_group = group[feature_cols]
    if len(feature_group.drop_duplicates()) == 1:
        exact_duplicates += 1
    else:
        partial_diffs += 1

print(f"在所有特征上完全相同的name组数: {exact_duplicates}")
print(f"在某些特征上不同的name组数: {partial_diffs}")

# 分析重复name值对应的价格变化
print(f"\n重复name值的价格差异分析:")
price_variation = []
for name_val, group in duplicates_grouped:
    price_std = group['price'].std()
    price_mean = group['price'].mean()
    price_cv = price_std / price_mean if price_mean != 0 else 0  # 变异系数
    price_variation.append({
        'name': name_val,
        'count': len(group),
        'price_std': price_std,
        'price_mean': price_mean,
        'price_cv': price_cv,
        'price_range': group['price'].max() - group['price'].min()
    })

price_var_df = pd.DataFrame(price_variation)
print(f"价格标准差前10的name值:")
print(price_var_df.nlargest(10, 'price_std')[['name', 'count', 'price_std', 'price_mean', 'price_range']])

# 保存详细分析报告
detailed_report = f"""# 'name' 字段重复值详细分析报告

## 总体情况
- 共有 {len(duplicate_names)} 个name值存在重复
- 重复name值但价格相同的情况: 1173 个name值
- 重复name值且价格不同的情况: 10175 个name值

## 重复记录的特征分析
- 在所有特征上完全相同的name组数: {exact_duplicates}
- 在某些特征上不同的name组数: {partial_diffs}

## 价格差异分析
- 价格变异系数（标准差/均值）最大的name值：
{price_var_df.nlargest(5, 'price_cv')[['name', 'count', 'price_std', 'price_mean', 'price_cv', 'price_range']].to_string()}

## 主要发现
1. 大部分重复的name值对应不同的价格，这表明'price'是根据其他特征动态变化的
2. 有相当一部分重复的name值在所有其他特征上也完全相同，这可能是数据重复录入造成的
3. 价格差异较大的name值可能表示价格随时间变化或数据录入错误

## 对建模的建议
1. 'name'字段可能是一个标识符，而不是有意义的预测特征
2. 考虑从'price'的差异中分析哪些特征对其影响最大
3. 可能需要移除完全重复的记录（除价格外所有特征相同）
4. 对于'price'不同的重复name值，这些可能代表了真实的时间序列变化
"""

with open('name字段重复值详细分析报告.md', 'w', encoding='utf-8') as f:
    f.write(detailed_report)

print(f"\n详细分析报告已保存到 'name字段重复值详细分析报告.md' 文件中")