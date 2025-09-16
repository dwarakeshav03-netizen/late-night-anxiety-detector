import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
df = pd.read_csv('anxiety_data.csv')

# Prepare features and target
X = df[['screen_time', 'app_switches', 'typing_speed', 'backspaces', 'social_time']]
y = df['anxiety_score']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, 'anxiety_model.joblib')
print("Model saved successfully!")
