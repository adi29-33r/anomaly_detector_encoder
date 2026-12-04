import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))

from preprocessing import preprocess_data, save_preprocessing_outputs
from load_data import load_ai4i_csv


def main() -> None:
    df = load_ai4i_csv()
    result = preprocess_data(df)
    output_paths = save_preprocessing_outputs(result)

    print("Dataset successfully loaded.")
    print(f"Dataset dimensions: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nPreprocessing completed.")
    print(f"Normal training observations: {result.train_count}")
    print(f"Normal validation observations: {result.validation_count}")
    print(
        "Test set: "
        f"{result.test_normal_count} normal + "
        f"{result.test_failure_count} failed "
        f"= {len(result.test_labels)} observations"
    )
    print(f"Training feature shape: {result.train.shape}")
    print(f"Validation feature shape: {result.validation.shape}")
    print(f"Test feature shape: {result.test.shape}")
    print("\nScaler fitted only on normal training observations.")
    print("\nGenerated files:")
    for output_name, output_path in output_paths.items():
        print(f"- {output_name}: {output_path}")


if __name__ == "__main__":
    main()
