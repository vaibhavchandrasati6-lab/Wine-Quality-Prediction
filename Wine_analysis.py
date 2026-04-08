# Import necessary libraries
import numpy as np                    # For numerical operations
import pandas as pd                  # For data handling
import matplotlib.pyplot as plt      # For plotting graphs
import seaborn as sns                # For advanced visualization

# Import machine learning tools
from sklearn.model_selection import train_test_split   # For splitting dataset
from sklearn.ensemble import RandomForestClassifier    # Random Forest model
from sklearn.metrics import accuracy_score             # To evaluate model

# -------------------- DATA LOADING --------------------

# Load dataset
df = pd.read_csv("winequality-red.csv", encoding_errors='ignore')

# Display first 5 rows
print(df.head())

# Check missing values
print(df.isna().sum())

# Get statistical summary
print(df.describe())


# -------------------- DATA VISUALIZATION --------------------

# Count plot: shows distribution of wine quality
sns.catplot(x='quality', data=df, kind='count', palette='Set2')
plt.show()

# Bar plot: shows relation between quality and volatile acidity
sns.barplot(x='quality', y='volatile acidity', data=df, palette='Set1')
plt.show()

# Correlation matrix
correlation = df.corr()

# Heatmap to visualize correlation
plt.figure(figsize=(8,6))
sns.heatmap(correlation, cbar=True, square=True, fmt='.1f', annot=True, cmap='pink')
plt.show()


# -------------------- DATA PREPARATION --------------------

# Features (independent variables)
X = df.drop("quality", axis=1)

# Target variable (convert into binary classification)
# If quality > 7 → Good (1), else Bad (0)
y = df["quality"].apply(lambda y: 1 if y > 7 else 0)

# Split data into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=24)


# -------------------- MODEL TRAINING --------------------

# Create Random Forest model
model = RandomForestClassifier()

# Train model
model.fit(X_train, y_train)


# -------------------- MODEL EVALUATION --------------------

# Make predictions on test data
y_pred = model.predict(X_test)

# Calculate accuracy
score = accuracy_score(y_pred, y_test)

# Print accuracy
print(f"The accuracy of the model is: {score}")


# -------------------- PREDICTION ON NEW DATA --------------------

# Example input data (features of a new wine sample)
input_data = (7.5, 0.5, 0.36, 6.1, 0.071, 17.0, 102.0, 0.9978, 3.35, 0.8, 10.5)

# Convert to numpy array
input_data_as_numpy_array = np.asarray(input_data)

# Reshape for model input (2D array required)
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

# Make prediction
prediction = model.predict(input_data_reshaped)

# Output result
if prediction[0] == 1:
    print('Good Quality Wine')
else:
    print('Bad Quality Wine')