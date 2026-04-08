# 🍷 Wine Quality Prediction using Machine Learning

## 📌 Project Overview

This project predicts whether a wine is of **good quality** or **bad quality** using a Machine Learning model.
We use the **Random Forest Classifier** to perform binary classification on the wine dataset.

---

## 📂 Dataset

* Dataset used: **Wine Quality (Red Wine) Dataset**
* File: `winequality-red.csv`
* Contains physicochemical properties like:

  * Fixed acidity
  * Volatile acidity
  * Citric acid
  * pH
  * Alcohol
  * etc.

---

## 🎯 Objective

* Convert wine quality into **binary classification**:

  * `1` → Good Quality (quality > 7)
  * `0` → Bad Quality (quality ≤ 7)
* Train a model to predict wine quality based on features

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

---

## 📊 Data Visualization

The project includes:

* Count plot for wine quality distribution
* Bar plot (quality vs volatile acidity)
* Correlation heatmap

---

## ⚙️ Model Used

* **Random Forest Classifier**

---

## 🔄 Workflow

1. Load dataset
2. Perform data analysis
3. Visualize data
4. Prepare features & target
5. Split dataset (Train/Test)
6. Train model
7. Evaluate accuracy
8. Make predictions on new data

---

## 📈 Model Evaluation

* Metric used: **Accuracy Score**

---

## 🧪 Example Prediction

```python
input_data = (7.5, 0.5, 0.36, 6.1, 0.071, 17.0, 102.0, 0.9978, 3.35, 0.8, 10.5)
```

**Output:**

```
Bad Quality Wine
```

---


## 🚀 Future Improvements

* Hyperparameter tuning (GridSearchCV)
* Try other models (SVM, Logistic Regression)
* Improve feature engineering
* Deploy using Flask/Streamlit

---

## 📌 Author

* Vaibhav Chandra Sati

---

## ⭐ Conclusion

This project demonstrates how Machine Learning can be used to classify wine quality effectively using real-world data.
