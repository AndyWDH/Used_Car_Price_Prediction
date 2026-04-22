import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

# 读取数据
print("读取训练数据...")
train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', engine='python')
print(f"训练数据形状: {train_df.shape}")
print(f"列名: {list(train_df.columns)}")

print("\n读取测试数据...")
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', engine='python')
print(f"测试数据形状: {test_df.shape}")
print(f"列名: {list(test_df.columns)}")

# 数据类型转换：将object列转换为数值型
object_cols = ['power', 'kilometer', 'notRepairedDamage', 'gearbox']
for col in object_cols:
    if col in train_df.columns:
        # 将'-'转换为NaN，然后转换为数值
        train_df[col] = train_df[col].replace('-', np.nan)
        train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
        if col in test_df.columns:  # 确保测试集也有该列
            test_df[col] = test_df[col].replace('-', np.nan)
            test_df[col] = pd.to_numeric(test_df[col], errors='coerce')

print("\n转换后的数据类型:")
print(train_df[['power', 'kilometer', 'notRepairedDamage', 'gearbox']].dtypes)

# 基本信息统计
print("\n" + "="*50)
print("训练数据基本信息:")
print(train_df.info())

print("\n" + "="*50)
print("训练数据描述性统计:")
print(train_df.describe())

print("\n" + "="*50)
print("测试数据基本信息:")
print(test_df.info())

print("\n" + "="*50)
print("测试数据描述性统计:")
print(test_df.describe())

# 检查缺失值
print("\n" + "="*50)
print("训练数据缺失值统计:")
print(train_df.isnull().sum().sort_values(ascending=False))

print("\n" + "="*50)
print("测试数据缺失值统计:")
print(test_df.isnull().sum().sort_values(ascending=False))

# 检查重复值
print("\n" + "="*50)
print("训练数据重复行数量:", train_df.duplicated().sum())
print("测试数据重复行数量:", test_df.duplicated().sum())

# 目标变量price的分布分析
print("\n" + "="*50)
print("目标变量price分析:")
price_stats = train_df['price'].describe()
print(price_stats)
print(f"价格偏度: {train_df['price'].skew()}")
print(f"价格峰度: {train_df['price'].kurt()}")

# 检查异常值 - 价格
print(f"价格 > 10000 的记录数量: {(train_df['price'] > 10000).sum()}")
print(f"价格 < 0 的记录数量: {(train_df['price'] < 0).sum()}")
print(f"价格 == 0 的记录数量: {(train_df['price'] == 0).sum()}")

# 创建EDA可视化图表
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. 价格分布直方图
axes[0, 0].hist(train_df['price'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('二手车价格分布直方图')
axes[0, 0].set_xlabel('价格')
axes[0, 0].set_ylabel('频数')

# 2. 价格箱线图
axes[0, 1].boxplot(train_df['price'], vert=True)
axes[0, 1].set_title('二手车价格箱线图')
axes[0, 1].set_ylabel('价格')

# 3. 价格对数分布直方图（处理偏态）
axes[1, 0].hist(np.log1p(train_df['price']), bins=50, edgecolor='black', alpha=0.7)
axes[1, 0].set_title('二手车价格对数分布直方图')
axes[1, 0].set_xlabel('log(1+价格)')
axes[1, 0].set_ylabel('频数')

# 4. 行驶里程分布
# 只绘制非空值的行驶里程分布
valid_kilometer = train_df['kilometer'].dropna()
axes[1, 1].hist(valid_kilometer, bins=30, edgecolor='black', alpha=0.7)
axes[1, 1].set_title('行驶里程分布')
axes[1, 1].set_xlabel('行驶里程(万公里)')
axes[1, 1].set_ylabel('频数')

plt.tight_layout()
plt.savefig('eda_basic_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# 处理日期字段 - 检查并转换regDate
print("\n" + "="*50)
print("处理日期字段...")

# 检查regDate格式问题
def parse_regdate_safe(date_str):
    """安全解析regDate，处理异常日期格式"""
    try:
        date_str = str(int(date_str))
        if len(date_str) != 8:
            return np.nan
        year = int(date_str[:4])
        month = int(date_str[4:6])
        day = int(date_str[6:8])
        if 1900 <= year <= 2025 and 1 <= month <= 12 and 1 <= day <= 31:
            return pd.to_datetime(date_str, format='%Y%m%d')
        else:
            return np.nan
    except:
        return np.nan

# 生成注册年份
train_df['regDate_parsed'] = train_df['regDate'].apply(parse_regdate_safe)
train_df['regYear'] = train_df['regDate_parsed'].dt.year

# 输出regDate解析结果
print(f"regDate总记录数: {len(train_df)}")
print(f"成功解析的日期数: {train_df['regDate_parsed'].notna().sum()}")
print(f"无法解析的日期数: {train_df['regDate_parsed'].isna().sum()}")
print(f"注册年份分布:")
print(train_df['regYear'].value_counts().sort_index().head(10))

# 检查一些异常的日期值
print(f"\n异常日期示例（年份小于1950或大于2025）:")
abnormal_years = train_df[(train_df['regYear'] < 1950) | (train_df['regYear'] > 2025)]
print(abnormal_years['regYear'].value_counts() if not abnormal_years.empty else "没有异常年份")

# 更新年份为合理的范围
train_df.loc[train_df['regYear'] > 2025, 'regYear'] = np.nan
train_df.loc[train_df['regYear'] < 1950, 'regYear'] = np.nan

# 分析分类变量
print("\n" + "="*50)
print("分类变量分析:")
print("bodyType 值分布:")
print(train_df['bodyType'].value_counts().head(10))

print("\nfuelType 值分布:")
print(train_df['fuelType'].value_counts().head(10))

print("\ngearbox 值分布:")
print(train_df['gearbox'].value_counts().head(10))

print("\nbrand 值分布:")
print(train_df['brand'].value_counts().head(10))

print("\nnotRepairedDamage 值分布:")
print(train_df['notRepairedDamage'].value_counts())

print("\nseller 值分布:")
print(train_df['seller'].value_counts())

print("\nofferType 值分布:")
print(train_df['offerType'].value_counts())

# 价格与分类变量的关系
print("\n" + "="*50)
print("价格与分类变量的关系分析:")

# 确保列为数值型以进行分组操作
train_df['bodyType'] = pd.to_numeric(train_df['bodyType'], errors='coerce')
train_df['fuelType'] = pd.to_numeric(train_df['fuelType'], errors='coerce')
train_df['gearbox'] = pd.to_numeric(train_df['gearbox'], errors='coerce')
train_df['brand'] = pd.to_numeric(train_df['brand'], errors='coerce')

# 价格与车身类型
price_by_bodytype = train_df.groupby('bodyType')['price'].agg(['count', 'mean', 'std']).round(2)
print("各车身类型的价格统计:")
print(price_by_bodytype.head(10))

# 价格与燃料类型
price_by_fueltype = train_df.groupby('fuelType')['price'].agg(['count', 'mean', 'std']).round(2)
print("\n各燃料类型的价格统计:")
print(price_by_fueltype.head(10))

# 价格与变速箱类型
price_by_gearbox = train_df.groupby('gearbox')['price'].agg(['count', 'mean', 'std']).round(2)
print("\n各变速箱类型的价格统计:")
print(price_by_gearbox.head(10))

# 价格与品牌
price_by_brand = train_df.groupby('brand')['price'].agg(['count', 'mean', 'std']).round(2)
print("\n各品牌的价格统计(前10):")
print(price_by_brand.head(10))

# 相关性分析 - 只分析数值型特征
print("\n" + "="*50)
print("数值型特征与价格的相关性分析:")
# 选择数值型特征进行相关性分析
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [col for col in numeric_cols if col != 'SaleID']  # 排除SaleID

# 计算与价格的相关性
price_corr = train_df[numeric_cols].corr()['price'].abs().sort_values(ascending=False)
print("与价格相关性最高的前10个特征:")
print(price_corr.head(10))

# 只选择数值型的v_特征进行相关性分析
v_cols = [col for col in numeric_cols if col.startswith('v_')]
v_corr_with_price = train_df[v_cols + ['price']].corr()['price'].abs().sort_values(ascending=False)
print(f"\n与价格相关性最高的v_特征（前10）:")
print(v_corr_with_price.head(10))

# 绘制相关性热力图（仅选择与价格相关性最高的特征）
plt.figure(figsize=(12, 10))
# 选择与价格相关性最高的15个特征进行可视化
top_corr_features = price_corr.head(15).index.tolist()
top_corr_features = [f for f in top_corr_features if f != 'price']  # 排除price本身
top_corr_features.append('price')  # 添加price

# 确保这些特征在数据中存在且为数值型
top_corr_features = [f for f in top_corr_features if f in train_df.columns and pd.api.types.is_numeric_dtype(train_df[f])]
if len(top_corr_features) > 1:  # 确保至少有2个特征
    corr_matrix = train_df[top_corr_features].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('与价格相关最高的特征热力图')
    plt.tight_layout()
    plt.savefig('price_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
else:
    print("没有足够的数值型特征进行相关性热力图分析")

print("\n" + "="*50)
print("EDA分析完成！")

# 保存分析结果到markdown
with open('eda_analysis_results.md', 'w', encoding='utf-8') as f:
    f.write("# 二手车价格预测数据探索性分析报告\n\n")
    f.write("## 1. 数据基本概览\n")
    f.write(f"训练集: {train_df.shape[0]} 行 x {train_df.shape[1]} 列\n")
    f.write(f"测试集: {test_df.shape[0]} 行 x {test_df.shape[1]} 列\n\n")
    
    f.write("## 2. 目标变量分析\n")
    f.write(f"- 价格均值: {train_df['price'].mean():.2f}\n")
    f.write(f"- 价格中位数: {train_df['price'].median():.2f}\n")
    f.write(f"- 价格偏度: {train_df['price'].skew():.2f} (正值表示右偏)\n")
    f.write(f"- 价格峰度: {train_df['price'].kurt():.2f}\n")
    f.write(f"- 价格异常值: >10000的有{train_df[train_df['price'] > 10000].shape[0]}条记录\n")
    f.write(f"- 价格异常值: <0的有{train_df[train_df['price'] < 0].shape[0]}条记录\n\n")
    
    f.write("## 3. 缺失值情况\n")
    f.write("训练集缺失值较多的列:\n")
    missing_train = train_df.isnull().sum()
    missing_train = missing_train[missing_train > 0].sort_values(ascending=False)
    for col, count in missing_train.head().items():
        f.write(f"- {col}: {count} ({count/len(train_df)*100:.2f}%)\n")
    
    f.write("\n测试集缺失值较多的列:\n")
    missing_test = test_df.isnull().sum()
    missing_test = missing_test[missing_test > 0].sort_values(ascending=False)
    for col, count in missing_test.head().items():
        f.write(f"- {col}: {count} ({count/len(test_df)*100:.2f}%)\n\n")
    
    f.write("## 4. 特征与价格相关性\n")
    f.write("与价格相关性最高的10个特征:\n")
    for col, corr in price_corr.head(10).items():
        f.write(f"- {col}: {corr:.3f}\n")

print("分析结果已保存到 eda_analysis_results.md")