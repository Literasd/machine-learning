import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 简单版本 - 只做基本比较
df = pd.read_excel("iris.xlsx")
X = df.drop(columns=['target'])
y = df['target']

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)

# 训练模型
models = {
    'Bagging': BaggingClassifier(DecisionTreeClassifier(), n_estimators=50),
    'Boosting': AdaBoostClassifier(n_estimators=50),
    'RandomForest': RandomForestClassifier(n_estimators=50)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name}: {acc:.4f}")