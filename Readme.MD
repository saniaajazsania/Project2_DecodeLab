# Data Classification Using AI 🌸

This is **Project 2** of my **Artificial Intelligence Internship at DecodeLabs** (Batch 2026).

Building on Project 1 (rule-based logic), this project moves into **Supervised Learning** — instead of writing rules myself, I trained a machine learning model to learn patterns from labeled data and make predictions on new, unseen data.

## 📌 About the Project

A classification model built using the **K-Nearest Neighbors (KNN)** algorithm on the classic **Iris flower dataset**. The model learns to identify a flower's species (Setosa, Versicolor, or Virginica) based on 4 measurements: sepal length, sepal width, petal length, and petal width.

This project focuses on:
- Data handling and preprocessing
- Supervised learning basics
- Model training, testing, and evaluation

## 🎯 Goal

Build a basic classification model using a small dataset, following the full machine learning pipeline: load data → split into train/test → scale features → train a model → evaluate its performance.

## ✅ Key Requirements Implemented

- [x] Load and understand a dataset (Iris — built into scikit-learn)
- [x] Split data into training and testing sets (80/20 split)
- [x] Feature scaling using `StandardScaler`
- [x] Apply a classification algorithm (K-Nearest Neighbors, K=5)
- [x] Evaluate using Accuracy, Confusion Matrix, and F1 Score
- [x] Predict the species of a brand-new, unseen flower sample

## 🛠️ Tech Stack

- Python 3
- scikit-learn
- pandas

## 🚀 How to Run

1. Clone this repository:
   ```bash
   git clone https://github.com/saniaajazsania/Project2_DecodeLab.git
   cd Project2_DecodeLab
   ```

2. Install dependencies:
   ```bash
   python -m pip install scikit-learn pandas
   ```

3. Run the classifier:
   ```bash
   python classifier.py
   ```

## 📊 Sample Output

```
Accuracy: 93.33%
F1 Score: 0.93

Confusion Matrix:
[[10  0  0]
 [ 0 10  0]
 [ 0  2  8]]
```

## 📂 Project Structure

```
.
├── classifier.py   # Main classification model & pipeline
└── README.md       # Project documentation
```

## 💡 What I Learned

- The difference between rule-based logic (Project 1) and supervised learning (Project 2) — "We do not write the rules; we provide history, and the machine derives the logic."
- Why feature scaling matters — without it, features with larger numeric ranges can unfairly dominate distance-based algorithms like KNN
- Why train/test splitting is essential — testing on unseen data gives an honest measure of how well the model generalizes
- Why accuracy alone can be misleading (the "Accuracy Mirage") — especially on imbalanced datasets — and why Confusion Matrix and F1 Score give a fuller picture
- The K-Nearest Neighbors algorithm and how the choice of "K" affects overfitting vs underfitting

## 🔮 Future Improvements

- Compare KNN against other algorithms (Logistic Regression, Decision Trees)
- Experiment with different values of K to see the effect on accuracy
- Visualize the dataset and decision boundaries with plots
- Test the model with a larger or completely different dataset

---

**Internship:** DecodeLabs — Artificial Intelligence Track
**Project:** 2 of the Industrial Training Kit (Batch 2026)