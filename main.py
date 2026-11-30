import os
import joblib

from loader import load_dataset, filter_dataset

from train import (
    FEATURE_COLUMNS,
    build_feature_table,
    split_dataset,
    train_baseline,
    train_random_forest
)

from evaluate import (
    evaluate_model,
    print_classification_report,
    plot_confusion_matrix,
    plot_feature_importance
)

from robustness import (
    run_robustness_experiment,
    summarize_results,
    plot_robustness_curve,
    plot_robustness_errorbar
)


def main():
    # Create the results folder
    os.makedirs("results", exist_ok=True)

    # Step 1: Load and filter the dataset
    print("\nStep 1: Loading dataset...")

    df = load_dataset()
    filtered_df = filter_dataset(df)

    print("Original dataset:", df.shape)
    print("Filtered dataset:", filtered_df.shape)

    # Step 2: Extract features
    print("\nStep 2: Extracting features...")

    features_df = build_feature_table(filtered_df)

    print("Feature table:", features_df.shape)

    # Step 3: Split the dataset
    print("\nStep 3: Splitting dataset...")

    X_train, X_test, y_train, y_test = split_dataset(
        features_df
    )

    print("Training set:", X_train.shape)
    print("Testing set:", X_test.shape)

    # Step 4: Train and evaluate the baseline model
    print("\nStep 4: Training baseline model...")

    baseline_model = train_baseline(X_train, y_train)

    _, baseline_accuracy, baseline_f1 = evaluate_model(
        baseline_model, X_test, y_test
    )

    print("Baseline Accuracy:", baseline_accuracy)
    print("Baseline Macro F1:", baseline_f1)

    # Step 5: Train and evaluate random forest
    print("\nStep 5: Training random forest...")

    rf_model = train_random_forest(X_train, y_train)

    rf_predictions, rf_accuracy, rf_f1 = evaluate_model(
        rf_model, X_test, y_test
    )

    print("Random Forest Accuracy:", rf_accuracy)
    print("Random Forest Macro F1:", rf_f1)

    # Step 6: Analyze model performance
    print("\nStep 6: Evaluating model...")

    print_classification_report(y_test, rf_predictions)

    plot_confusion_matrix(y_test, rf_predictions)

    importance_df = plot_feature_importance(
        rf_model, FEATURE_COLUMNS
    )

    # Step 7: Run robustness experiments
    print("\nStep 7: Running robustness experiments...")

    test_wafers = filtered_df.loc[
        X_test.index, "waferMap"
    ]

    repeated_df = run_robustness_experiment(
        rf_model,
        test_wafers,
        y_test,
        FEATURE_COLUMNS
    )

    # Step 8: Analyze robustness results
    print("\nStep 8: Analyzing robustness results...")

    summary_df = summarize_results(repeated_df)

    print(summary_df)

    plot_robustness_curve(repeated_df)
    plot_robustness_errorbar(summary_df)

    # Step 9: Save experimental results
    print("\nStep 9: Saving results...")

    features_df.to_csv(
        "results/features.csv", index=True
    )

    importance_df.to_csv(
        "results/feature_importance.csv", index=False
    )

    repeated_df.to_csv(
        "results/robustness_trials.csv", index=False
    )

    summary_df.to_csv(
        "results/robustness_summary.csv", index=False
    )

    joblib.dump(
        rf_model, "results/random_forest.joblib"
    )

    print("\nProject completed successfully!")
    print("Results saved in the results folder.")


if __name__ == "__main__":
    main()