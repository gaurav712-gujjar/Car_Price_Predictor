# train_model.py

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("cars - cars.csv")

# Drop missing values
df = df.dropna()

# Encode categorical columns
le_fuel = LabelEncoder()
le_transmission = LabelEncoder()
le_owner = LabelEncoder()

df['fuel'] = le_fuel.fit_transform(df['fuel'])
df['transmission'] = le_transmission.fit_transform(df['transmission'])
df['owner'] = le_owner.fit_transform(df['owner'])

# Features and Target
X = df[['year', 'km_driven', 'fuel', 'transmission', 'owner']]
y = df['selling_price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
r2 = r2_score(y_test, y_pred)
print("Model R2 Score (Accuracy):", round(r2 * 100, 2), "%")

# Save model + encoders
joblib.dump({
    "model": model,
    "fuel_encoder": le_fuel,
    "transmission_encoder": le_transmission,
    "owner_encoder": le_owner
}, "model.pkl")

print("Model saved successfully ✅")