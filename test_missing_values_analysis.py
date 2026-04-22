import pandas as pd

# 读取测试数据集
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=' ')

print("=== 测试数据集缺失值统计 ===")
print("总行数:", len(test_df))

# 计算每个字段的缺失值数量和比例
missing_data = pd.DataFrame({
    '字段名': test_df.columns,
    '缺失数量': test_df.isnull().sum(),
    '缺失比例': test_df.isnull().sum() / len(test_df) * 100
})

print("\n有缺失值的字段详情:")
missing_data_with_values = missing_data[missing_data['缺失数量'] > 0]
if len(missing_data_with_values) > 0:
    for idx, row in missing_data_with_values.iterrows():
        print(f"字段: {row['字段名']}, 缺失数量: {row['缺失数量']}, 缺失比例: {row['缺失比例']:.2f}%")
else:
    print("没有发现缺失值")

print("\n测试集特殊值检查 (notRepairedDamage):")
if 'notRepairedDamage' in test_df.columns:
    print("值计数:")
    print(test_df['notRepairedDamage'].value_counts())
    print(f"值为'-'的数量: {(test_df['notRepairedDamage'] == '-').sum()}")
else:
    print("测试集中没有 notRepairedDamage 列")

# 保存测试集缺失值报告
report_content = f"""# 测试数据集缺失值分析报告

## 数据集信息
- 数据集大小: {len(test_df)} 行 × {len(test_df.columns)} 列

## 缺失值统计
| 字段名 | 缺失数量 | 缺失比例(%) |
|--------|----------|-------------|
"""

for idx, row in missing_data.iterrows():
    report_content += f"| {row['字段名']} | {row['缺失数量']} | {row['缺失比例']:.2f} |\n"

report_content += f"""
## 缺失值总结

"""

for idx, row in missing_data_with_values.iterrows():
    report_content += f"- {row['字段名']}: {row['缺失数量']} 个缺失值 ({row['缺失比例']:.2f}%)\n"

if 'notRepairedDamage' in test_df.columns:
    report_content += f"""
## 特殊值分析 (notRepairedDamage)

- notRepairedDamage 列值计数:
{test_df['notRepairedDamage'].value_counts().to_string()}

- 值为'-'的数量: {(test_df['notRepairedDamage'] == '-').sum()}
"""

with open('测试集缺失值分析报告.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print(f"\n测试集缺失值分析报告已保存到 '测试集缺失值分析报告.md' 文件中")