import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/diabetes_012_health_indicators_BRFSS2015.csv')

summary = df.describe(include='all')
print(summary)

# plt.figure()
# df['Diabetes_012'].value_counts().sort_index().plot(kind='bar')
# plt.title('Распределение целевой метки (Diabetes_012)')
# plt.xlabel('Класс')
# plt.ylabel('Количество')
# plt.tight_layout()
# plt.show()


print("=" * 50)
print("Числовые признаки")

for sign in ["BMI", "MentHlth", "PhysHlth"]:
    print(f"{sign}:")
    print(f"  Среднее: {df[sign].mean():.2f}")
    print(f"  Медиана: {df[sign].median():.2f}")
    print(f"  Стандартное отклонение: {df[sign].std():.2f}")
    print(f"  Минимум: {df[sign].min():.2f}")
    print(f"  Максимум: {df[sign].max():.2f}")
    print(f"  25-й перцентиль: {df[sign].quantile(0.25):.2f}")
    print(f"  75-й перцентиль: {df[sign].quantile(0.75):.2f}")
    print(f"  Количество уникальных значений: {df[sign].nunique()}")


print("=" * 50)
print("Ординальные признаки (порядковые)")

for sign in ["Age", "Education", "Income", "GenHlth"]:
    print(f"{sign}:")
    print(df[sign].value_counts().sort_index())
    print(f"\nМода (наиболее частая категория): {df[sign].mode()[0]}")

print("=" * 50)
print("Бинарные/категориальные признаки")

binary_features = ['HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke',
                   'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                   'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk', 'Sex']

for feature in binary_features:
    print(f"\n{feature}:")
    print(df[feature].value_counts())
    print(f"Доля '1': {df[feature].mean():.2%}")


print("Пропущенные значения по признакам:")
print(df.isnull().sum())
print(f"\nОбщее количество пропусков: {df.isnull().sum().sum()}")
print(f"Доля пропусков в данных: {df.isnull().sum().sum() / (len(df) * len(df.columns)):.2%}")


print("Распределение целевой переменной Diabetes_012:")
print(df['Diabetes_012'].value_counts().sort_index())
print(f"\nПроцентное распределение:")
print(df['Diabetes_012'].value_counts(normalize=True).sort_index() * 100)


# Корреляция числовых признаков с целевой переменной
numeric_features = ['BMI', 'MentHlth', 'PhysHlth']
for feature in numeric_features:
    correlation = df[feature].corr(df['Diabetes_012'])
    print(f"Корреляция {feature} с Diabetes_012: {correlation:.3f}")