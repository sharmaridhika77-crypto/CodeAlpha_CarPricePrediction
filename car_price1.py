import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Manual Car Dataset
data = {
    "Year": [2018, 2017, 2015, 2019, 2016, 2014, 2020, 2013],
    "Present_Price": [5.5, 7.2, 4.8, 9.0, 6.1, 3.5, 10.2, 2.8],
    "Kms_Driven": [35000, 42000, 50000, 22000, 41000, 60000, 15000, 70000],
    "Owner": [0, 1, 0, 0, 1, 2, 0, 2],
    "Selling_Price": [4.8, 6.0, 3.9, 8.2, 5.0, 2.5, 9.3, 1.9]
}

# Create DataFrame
df = pd.DataFrame(data)

print(df)

# Features & Target
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
score = r2_score(y_test, pred)

print("Model Accuracy:", score)
print("Predicted Prices:", pred)