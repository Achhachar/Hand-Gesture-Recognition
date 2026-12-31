import os
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from features import DEFAULT_HOG_PARAMS, load_dataset_matrices
from preprocessing import DEFAULT_CONFIG

# make 2 participants for training, and 1 for testing 
def split_by_participant(
    participants,
    train_participants=("participant_01", "participant_02"),
    test_participant="participant_03",
):
    train_mask = np.isin(participants, train_participants)
    test_mask = participants == test_participant

    if not np.any(train_mask):
        raise ValueError(f"No training samples found for {train_participants}")
    if not np.any(test_mask):
        raise ValueError(f"No test samples found for {test_participant}")

    return train_mask, test_mask


def get_model_specs():
    return {
        "M1_pixels_knn": {
            "feature_type": "pixels",
            "estimator": KNeighborsClassifier(n_neighbors=5),
        },
        "M2_pixels_svm": {
            "feature_type": "pixels",
            "estimator": SVC(kernel="rbf", C=10, gamma="scale"),
        },
        "M3_hog_knn": {
            "feature_type": "hog",
            "estimator": KNeighborsClassifier(n_neighbors=5),
        },
        "M4_hog_svm": {
            "feature_type": "hog",
            "estimator": SVC(kernel="rbf", C=10, gamma="scale"),
        },
    }


def train_all_models(data, train_mask):
    specs = get_model_specs()
    y_train = data["y"][train_mask]
    trained_models = {}

    for name, spec in specs.items():
        feature_type = spec["feature_type"]
        x_key = "X_pixels" if feature_type == "pixels" else "X_hog"
        x_train = data[x_key][train_mask]

        model = spec["estimator"]
        model.fit(x_train, y_train)

        trained_models[name] = {
            "name": name,
            "feature_type": feature_type,
            "model": model,
        }

    return trained_models


def save_models(
    trained_models,
    output_dir="models",
    final_model_key="M4_hog_svm",
    hog_params=None,
    preprocessing_config=None,
):
    os.makedirs(output_dir, exist_ok=True)
    h_params = DEFAULT_HOG_PARAMS if hog_params is None else hog_params
    p_config = DEFAULT_CONFIG if preprocessing_config is None else preprocessing_config

    all_bundle = {
        "models": trained_models,
        "hog_params": h_params,
        "preprocessing_config": p_config,
    }
    all_path = os.path.join(output_dir, "all_models.joblib")
    joblib.dump(all_bundle, all_path)

    selected = trained_models[final_model_key]
    final_bundle = {
        "name": selected["name"],
        "feature_type": selected["feature_type"],
        "model": selected["model"],
        "hog_params": h_params,
        "preprocessing_config": p_config,
    }
    final_path = os.path.join(output_dir, "final_model.joblib")
    joblib.dump(final_bundle, final_path)

    return all_path, final_path


def run_training(
    dataset_dir="dataset",
    output_dir="models",
    train_participants=("participant_01", "participant_02"),
    test_participant="participant_03",
    final_model_key="M4_hog_svm",
):
    data = load_dataset_matrices(dataset_dir=dataset_dir)
    train_mask, test_mask = split_by_participant(
        data["participants"],
        train_participants=train_participants,
        test_participant=test_participant,
    )

    print(f"Training samples: {int(np.sum(train_mask))}")
    print(f"Test samples: {int(np.sum(test_mask))}")

    trained_models = train_all_models(data, train_mask)
    all_path, final_path = save_models(
        trained_models,
        output_dir=output_dir,
        final_model_key=final_model_key,
    )

    print(f"Saved all models to: {all_path}")
    print(f"Saved final model ({final_model_key}) to: {final_path}")


if __name__ == "__main__":
    run_training()