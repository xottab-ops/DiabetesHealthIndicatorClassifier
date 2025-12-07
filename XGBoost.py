import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from dataset_preparation import normalize_dataset, create_preprocess

df = pd.read_csv("data/diabetes_012_health_indicators_BRFSS2015.csv")

normalized_data = normalize_dataset(df)

X_train = normalized_data['X_train']
y_train = normalized_data['y_train']
X_test = normalized_data['X_test']
y_test = normalized_data['y_test']
class_weight_dict = normalized_data['class_weight']
y = df["Diabetes_012"]

simple_preprocessor = create_preprocess()

model = Pipeline(steps=[
    ("preprocess", simple_preprocessor),
    ("clf", XGBClassifier(
        objective="multi:softprob",
        num_class=len(y.unique()),
        learning_rate=0.05,
        max_depth=5,
        n_estimators=500,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss"
    ))
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("XGBoost Results:")
print(classification_report(y_test, y_pred))
