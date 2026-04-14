import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("ecommerce_dataset.csv")

# Create target column (High spender)
df['high_spender'] = df['purchase_amount'].apply(lambda x: 1 if x > 2500 else 0)

# Features (X) and Target (y)
X = df[['age', 'purchase_frequency']]
y = df['high_spender']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
print("Model Accuracy:", accuracy_score(y_test, pred))