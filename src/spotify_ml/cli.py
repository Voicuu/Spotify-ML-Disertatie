from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import pandas as pd
from tabulate import tabulate

from spotify_ml.config import MODEL_DIR
from spotify_ml.data_loading import load_and_clean_data
from spotify_ml.modeling import model_artifact_name, run_models
from spotify_ml.transformation import transform_data


def display_results(filepath: Path) -> None:
    results_df = pd.read_csv(filepath)
    print(tabulate(results_df, headers="keys", tablefmt="psql"))


def display_example_cases(
    cases_with_mode_path: Path, best_model_path: Path, column_transformer_path: Path
) -> None:
    with open(column_transformer_path, "rb") as f:
        ctr = pickle.load(f)
    with open(best_model_path, "rb") as f:
        best_model = pickle.load(f)
    cases_with_mode = pd.read_csv(cases_with_mode_path)
    cases_X_transformed = ctr.transform(
        cases_with_mode.drop(
            ["popularity_level", "explicit", "id", "release_date"],
            axis=1,
            errors="ignore",
        )
    )
    cases_with_mode["predicted_popularity"] = best_model.predict(cases_X_transformed)
    desired_columns = [
        "artists",
        "name",
        "popularity",
        "popularity_level",
        "predicted_popularity",
    ]
    print(tabulate(cases_with_mode[desired_columns].head(10), headers="keys", tablefmt="psql"))


def train_models(model_dir: Path) -> None:
    df = load_and_clean_data()
    (
        X_train_preprocessed,
        X_test_preprocessed,
        y_train,
        y_test,
        _,
        column_transformer,
    ) = transform_data(df, [])

    run_models(X_train_preprocessed, X_test_preprocessed, y_train, y_test, model_dir)

    with open(model_dir / "column_transformer.pkl", "wb") as f:
        pickle.dump(column_transformer, f)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Spotify ML CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train models and save artifacts")
    train_parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help="Directory to store trained models and artifacts",
    )

    results_parser = subparsers.add_parser(
        "show-results", help="Display stored results and sample predictions"
    )
    results_parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help="Directory containing model artifacts",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    model_dir = args.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "train":
        train_models(model_dir)
        return

    if args.command == "show-results":
        results_csv_path = model_dir / "results.csv"
        cases_with_mode_path = model_dir / "cases_with_mode.csv"
        best_model_name_path = model_dir / "best_model_name.txt"
        column_transformer_path = model_dir / "column_transformer.pkl"

        if results_csv_path.is_file():
            display_results(results_csv_path)

        if cases_with_mode_path.is_file() and best_model_name_path.is_file():
            best_model_name = best_model_name_path.read_text().strip()
            best_model_path = model_dir / model_artifact_name(best_model_name)
            if best_model_path.is_file() and column_transformer_path.is_file():
                display_example_cases(
                    cases_with_mode_path, best_model_path, column_transformer_path
                )
            else:
                print("Model or transformer file not found. Please train the model.")
        else:
            print("Cases with mode file not found. Please run the app to generate it.")


if __name__ == "__main__":
    main()
