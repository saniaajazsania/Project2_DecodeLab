"""
Project 2: Data Classification Using AI
DecodeLabs Internship - Artificial Intelligence Track

"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score
import pandas as pd


# -------------------------------------------------------------------
# PHASE 1: INPUT -- Load and understand the dataset
# -------------------------------------------------------------------
def load_data():
    iris = load_iris()
    X = iris.data              # features: sepal length/width, petal length/width
    y = iris.target            # labels: 0=setosa, 1=versicolor, 2=virginica
    feature_names = iris.feature_names
    target_names = iris.target_names

    # Peek at the data as a DataFrame (easier to read)
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = [target_names[i] for i in y]
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")
    print(f"Total samples: {len(df)}")
    print(f"Classes: {list(target_names)}\n")

    return X, y, target_names


# -------------------------------------------------------------------
# PHASE 2: PROCESS -- Split, scale, and train
# -------------------------------------------------------------------
def train_model(X, y):
    # Split data: 80% training, 20% testing (shuffled to remove order bias)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features so no single measurement dominates distance calculations
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # learn scale from training data
    X_test_scaled = scaler.transform(X_test)         # apply same scale to test data

    # Instantiate and train (fit) the K-Nearest Neighbors model
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)

    return model, X_test_scaled, y_test


# -------------------------------------------------------------------
# PHASE 3: OUTPUT -- Predict and evaluate
# -------------------------------------------------------------------
def evaluate_model(model, X_test_scaled, y_test, target_names):
    predictions = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")

    print(f"Accuracy: {acc:.2%}")
    print(f"F1 Score: {f1:.2f}\n")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions), "\n")

    print("Classification Report:")
    print(classification_report(y_test, predictions, target_names=target_names))


# -------------------------------------------------------------------
# PHASE 4 (BONUS): Predict a brand new, unseen flower
# -------------------------------------------------------------------
def predict_new_sample(model, scaler, target_names):
    # Example: a new flower's measurements (sepal_len, sepal_wid, petal_len, petal_wid)
    new_flower = [[5.1, 3.5, 1.4, 0.2]]
    new_flower_scaled = scaler.transform(new_flower)
    prediction = model.predict(new_flower_scaled)
    print(f"New flower {new_flower[0]} --> Predicted species: {target_names[prediction[0]]}")


if __name__ == "__main__":
    X, y, target_names = load_data()

    # We need the same scaler used in training to transform new samples later,
    # so let's rebuild it here explicitly for the bonus step.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)

    evaluate_model(model, X_test_scaled, y_test, target_names)
    predict_new_sample(model, scaler, target_names)