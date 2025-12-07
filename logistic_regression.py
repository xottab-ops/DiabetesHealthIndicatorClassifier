import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from dataset_preparation import normalize_dataset, create_preprocess

df = pd.read_csv("data/diabetes_012_health_indicators_BRFSS2015.csv")

normalized_data = normalize_dataset(df)

X_train = normalized_data['X_train']
y_train = normalized_data['y_train']
X_test = normalized_data['X_test']
y_test = normalized_data['y_test']
class_weight_dict = normalized_data['class_weight']


simple_preprocessor = create_preprocess()

model = Pipeline(steps=[
    ("preprocess", simple_preprocessor),
    ("clf", LogisticRegression(
        max_iter=2000,
        multi_class="multinomial",
        solver="lbfgs"
    ))
])


model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Logistic Regression Results:")
print(classification_report(y_test, y_pred))
