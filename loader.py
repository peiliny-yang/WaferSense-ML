import os
import pandas as pd
import kagglehub


def load_dataset():
    # Download the WM-811K dataset
    path = kagglehub.dataset_download("qingyi/wm811k-wafer-map")

    # Get the full file path
    file_path = os.path.join(path, "LSWMD.pkl")

    # Load the dataset
    df = pd.read_pickle(file_path)

    return df


def clean_label(label):
    # If the label is empty, return None
    if label.size == 0:
        return None

    # Extract the label
    ty = label[0][0]

    return str(ty)


def filter_dataset(df):
    # Create a copy of the dataset
    df = df.copy()

    # Clean the classification labels
    df["clean_label"] = df["failureType"].apply(clean_label)

    # Select the four defect types
    selected_labels = [
        "Center",
        "Edge-Ring",
        "Scratch",
        "Donut"
    ]

    # Filter the dataset
    filtered_df = df[df["clean_label"].isin(selected_labels)]

    return filtered_df.copy()