import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Sample dataset
data = pd.DataFrame({
    'Age': [22, 45, 25, 35, 52, 23, 40],
    'Salary': [20000, 80000, 30000, 60000, 90000, 25000, 70000],
    'Churn': [0, 1, 0, 1, 1, 0, 1]
})

X = data[['Age', 'Salary']]
y = data['Churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
print("Model Accuracy:", model.score(X_test, y_test))