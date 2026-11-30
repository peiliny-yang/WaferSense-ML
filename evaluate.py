import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


def evaluate_model(model, X_test, y_test):
    # Make predictions
    predictions = model.predict(X_test)

    # Calculate evaluation scores
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    return predictions, accuracy, macro_f1


def print_classification_report(y_test, predictions):
    # Generate and display the classification report
    report = classification_report(
        y_test,
        predictions,
        digits=4
    )

    print(report)


def plot_confusion_matrix(y_test, predictions):
    # Define the label order
    labels = ["Center", "Donut", "Edge-Ring", "Scratch"]

    # Calculate the confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    # Create the visualization
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title("Random Forest Confusion Matrix")

    # Save the figure
    os.makedirs("results", exist_ok=True)

    plt.savefig(
        "results/confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_feature_importance(model, feature_columns):
    # Get the feature importance scores
    importance = model.feature_importances_

    # Create the DataFrame
    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": importance
    })

    # Sort by importance
    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    # Visualize feature importance
    plt.figure(figsize=(8, 4))

    plt.barh(
        importance_df["feature"],
        importance_df["importance"]
    )

    plt.gca().invert_yaxis()
    plt.xlabel("Feature Importance")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()

    # Save the results
    os.makedirs("results", exist_ok=True)

    plt.savefig(
        "results/feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return importance_df