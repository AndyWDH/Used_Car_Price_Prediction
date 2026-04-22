import csv

print("used_car_train_20200313.csv 的前5行数据（使用csv模块）：")
with open('used_car_train_20200313.csv', 'r', encoding='utf-8') as file:
    csv_reader = csv.reader(file)
    count = 0
    for row in csv_reader:
        print(f"第{count}行: {row}")
        count += 1
        if count >= 5:  # 只显示前5行
            break

print()
print("="*150)
print()

print("used_car_testB_20200421.csv 的前5行数据（使用csv模块）：")
with open('used_car_testB_20200421.csv', 'r', encoding='utf-8') as file:
    csv_reader = csv.reader(file)
    count = 0
    for row in csv_reader:
        print(f"第{count}行: {row}")
        count += 1
        if count >= 5:  # 只显示前5行
            break