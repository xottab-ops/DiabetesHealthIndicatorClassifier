import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter


def normalize_dataset(df, is_print=False):
    # Разделение на признаки и целевую переменную
    X = df.drop('Diabetes_012', axis=1)
    y = df['Diabetes_012']

    # Разделение на train/test (сохраняем тестовую выборку несбалансированной)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    if is_print:
        print("Исходное распределение в тренировочной выборке:")
        for cls, count in sorted(Counter(y_train).items()):
            print(f"  Класс {cls}: {count} ({count / len(y_train) * 100:.2f}%)")

    # Параметры балансировки
    target_class_1 = 30000  # Целевой размер класса 1 после SMOTE
    target_class_0 = 30000  # Целевой размер класса 0 после undersampling
    # Класс 2 остаётся как есть

    # 1. SMOTE для класса 1 (только если он есть и его мало)
    if 1 in Counter(y_train) and Counter(y_train)[1] < target_class_1:
        if is_print:
            print(f"\nПрименяем SMOTE для класса 1...")
        current_class_1 = Counter(y_train)[1]

        # SMOTE только для класса 1
        smote = SMOTE(
            sampling_strategy={1: target_class_1},
            random_state=42,
            k_neighbors=min(5, current_class_1 - 1)  # Адаптивный k для малых классов
        )
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        if is_print:
            print(f"  Сгенерировано {target_class_1 - current_class_1} примеров класса 1")
    else:
        X_train_balanced, y_train_balanced = X_train.copy(), y_train.copy()
        if is_print:
            print("\nSMOTE не применён (класс 1 отсутствует или уже достаточного размера)")

    # 2. Undersampling для класса 0
    if is_print:
        print(f"\nПрименяем Undersampling для класса 0...")
    current_class_0 = Counter(y_train_balanced)[0]

    if current_class_0 > target_class_0:
        undersampler = RandomUnderSampler(
            sampling_strategy={0: target_class_0},
            random_state=42
        )
        X_train_final, y_train_final = undersampler.fit_resample(X_train_balanced, y_train_balanced)
        if is_print:
            print(f"  Удалено {current_class_0 - target_class_0} примеров класса 0")
    else:
        X_train_final, y_train_final = X_train_balanced.copy(), y_train_balanced.copy()
        if is_print:
            print(f"  Undersampling не применён (класс 0 уже меньше целевого размера)")

    # 3. Вычисление весов классов для использования в моделях
    if is_print:
        print(f"\nВычисляем веса классов...")
    classes = np.unique(y_train_final)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train_final
    )
    class_weight_dict = dict(zip(classes, class_weights))

    if is_print:
        print("Веса классов для обучения моделей:")
        for cls, weight in sorted(class_weight_dict.items()):
            print(f"  Класс {cls}: {weight:.4f}")

    original_dist = dict(Counter(y_train))
    total = sum(original_dist.values())
    manual_weights = {}
    if is_print:
        for cls in [0, 1, 2]:
            if cls in original_dist:
                # Вес обратно пропорционален размеру класса
                manual_weights[cls] = total / (len(original_dist) * original_dist[cls])
                print(f"  Класс {cls}: {manual_weights[cls]:.4f}")

    if is_print:
        print("\n" + "=" * 60)
        print("ИТОГОВЫЕ РАСПРЕДЕЛЕНИЯ:")
        print("=" * 60)
        print("Тренировочная выборка ДО балансировки:")
        for cls, count in sorted(Counter(y_train).items()):
            print(f"  Класс {cls}: {count:6d} ({count / len(y_train) * 100:6.2f}%)")

        print("\nТренировочная выборка ПОСЛЕ балансировки:")
        for cls, count in sorted(Counter(y_train_final).items()):
            print(f"  Класс {cls}: {count:6d} ({count / len(y_train_final) * 100:6.2f}%)")

        print("\nТестовая выборка (оставлена несбалансированной):")
        for cls, count in sorted(Counter(y_test).items()):
            print(f"  Класс {cls}: {count:6d} ({count / len(y_test) * 100:6.2f}%)")

        print("\nРазмеры выборок:")
        print(f"  X_train_final: {X_train_final.shape}")
        print(f"  y_train_final: {y_train_final.shape}")
        print(f"  X_test:        {X_test.shape}")
        print(f"  y_test:        {y_test.shape}")

    return {
        'X_train': X_train_final,
        'y_train': y_train_final,
        'X_test': X_test,
        'y_test': y_test,
        'class_weight': class_weight_dict,
    }

def create_preprocess(is_simple=True):
    numeric_cols = ['BMI', 'MentHlth', 'PhysHlth']

    ordinal_cols = ['Age', 'Education', 'Income', 'GenHlth']

    binary_cols = [
        'HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke',
        'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
        'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk', 'Sex'
    ]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    ordinal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('scaler', StandardScaler())  # Или MinMaxScaler для сохранения в [0,1]
    ])

    binary_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))
        # Не нужно кодировать - они уже 0/1
    ])

    if is_simple:

        return ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_cols)
            ],
            remainder='passthrough'  # Пропускаем остальные признаки без изменений
        )

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('ord', ordinal_transformer, ordinal_cols),
            ('bin', binary_transformer, binary_cols)
        ],
        remainder='drop'  # Игнорируем все остальные колонки
    )
