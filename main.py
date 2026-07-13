# ==========================================
# OPTICROP - Smart Agricultural Production
# ==========================================

# Import Libraries
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB


# ==========================================
# Load Dataset
# ==========================================

data = pd.read_csv("dataset/Crop_recommendation.csv")


# ==========================================
# Display Dataset Information
# ==========================================

print("\n========== FIRST 5 ROWS ==========")
print(data.head())

print("\n========== LAST 5 ROWS ==========")
print(data.tail())

print("\n========== SHAPE ==========")
print(data.shape)

print("\n========== COLUMNS ==========")
print(data.columns)

print("\n========== DATASET INFO ==========")
data.info()

print("\n========== SUMMARY STATISTICS ==========")
print(data.describe())

print("\n========== MISSING VALUES ==========")
print(data.isnull().sum())


# ==========================================
# Feature Selection
# ==========================================

X = data.drop("label", axis=1)
y = data["label"]

print("\n========== FEATURES ==========")
print(X.head())

print("\n========== TARGET ==========")
print(y.head())


# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape :", X_train.shape)
print("Testing Data Shape  :", X_test.shape)


# ==========================================
# Decision Tree
# ==========================================

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)


# ==========================================
# Logistic Regression
# ==========================================

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)


# ==========================================
# KNN
# ==========================================

knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_test)

knn_accuracy = accuracy_score(y_test, knn_pred)


# ==========================================
# Random Forest
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)


# ==========================================
# Gaussian Naive Bayes
# ==========================================

nb_model = GaussianNB()

nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)

nb_accuracy = accuracy_score(y_test, nb_pred)


# ==========================================
# Model Comparison
# ==========================================

print("\n========== MODEL ACCURACY ==========")

print(f"Decision Tree        : {dt_accuracy*100:.2f}%")
print(f"Logistic Regression  : {lr_accuracy*100:.2f}%")
print(f"KNN                  : {knn_accuracy*100:.2f}%")
print(f"Random Forest        : {rf_accuracy*100:.2f}%")
print(f"Naive Bayes          : {nb_accuracy*100:.2f}%")


# ==========================================
# Predict Crop
# ==========================================

sample = [[90, 42, 43, 20.8, 82.0, 6.5, 202.9]]

prediction = rf_model.predict(sample)

print("\n===================================")
print("🌾 Recommended Crop :", prediction[0])
print("===================================")


# ==========================================
# Save Model
# ==========================================

with open("crop_model.pkl", "wb") as file:
    pickle.dump(rf_model, file)

print("\n✅ Model saved successfully as crop_model.pkl")