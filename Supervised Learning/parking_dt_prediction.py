import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 1. Provide the correct path
file_path = r"c:\Users\GEETHARANI\Desktop\ml assignment_prajin\Supervised Learning\parkingStream.csv"

print("Loading dataset...")
df = pd.read_csv(file_path)

print("Preprocessing data...")
# Data Preprocessing
# Extract Time of Day from Timestamp
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df['HourOfDay'] = df['Timestamp'].dt.hour
df['DayOfWeek'] = df['Timestamp'].dt.dayofweek

# Create binary target 'Status': Full (1) or Available (0)
# We will define 'Full' as occupancy being at least 90% of capacity to ensure we have enough 'Full' cases.
# A parking lot is practically full if it's over 90% occupied.
df['Status'] = np.where(df['Occupancy'] >= 0.9 * df['Capacity'], 1, 0)
print(f"Target distribution:\n{df['Status'].value_counts(normalize=True)}")

# Select features
features = ['Capacity', 'VehicleType', 'TrafficConditionNearby', 'QueueLength', 'IsSpecialDay', 'HourOfDay', 'DayOfWeek']
X = df[features].copy()
y = df['Status']

# Encode categorical variables
le_vehicle = LabelEncoder()
X['VehicleType'] = le_vehicle.fit_transform(X['VehicleType'])

le_traffic = LabelEncoder()
X['TrafficConditionNearby'] = le_traffic.fit_transform(X['TrafficConditionNearby'])

# Splitting the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("Training Decision Tree Classifier...")
# Model Building
# Decision Tree Classifier
clf = DecisionTreeClassifier(random_state=42, max_depth=5)
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)

# Output evaluation
print("\n--- Decision Tree Model Output ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
try:
    print(classification_report(y_test, y_pred, target_names=['Available (0)', 'Full (1)']))
except Exception as e:
    print(classification_report(y_test, y_pred))

print("Feature Importances:")
for feature, imp in zip(features, clf.feature_importances_):
    print(f" - {feature}: {imp:.4f}")
