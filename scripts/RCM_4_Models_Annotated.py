"""RCM thesis: three traditional ML models + PyTorch neural network (MLP).

Run:
    pip install pandas numpy scikit-learn xgboost torch
    python RCM_4_Models_Annotated.py --data claims_model_draft.csv --output model_results

Dataset: SYNTHETIC healthcare claims, denial_target = 1 for denied.
Protocol: historical 2021-2023 training, held-out 2024 testing.
MLP selection: 2021-2022 training / 2023 validation; final 2021-2023 refit.
Comments explain important modelling decisions, not basic Python expressions.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
FEATURES = [
    "payer_type", "provider_specialty", "place_of_service_code", "cpt_code",
    "primary_icd10_dx", "secondary_dx_count", "prior_auth_status",
    "modifier_clean", "documentation_completeness", "claim_amount_usd",
    "claim_quarter",
]
MLP_VARIANTS = {
    "MLP (all 11 features)": FEATURES,
    "MLP (without documentation)": [
        col for col in FEATURES if col != "documentation_completeness"
    ],
    "MLP (documentation only)": ["documentation_completeness"],
}


def load_and_engineer(data_path):
    """Reproduce the feature-engineering logic from the baseline notebook."""
    df = pd.read_csv(data_path, low_memory=False)
    required_fields = [
        "prior_auth_required", "prior_auth_obtained", "modifier", "claim_year",
        "denial_target", *[col for col in FEATURES if col not in {
            "prior_auth_status", "modifier_clean"
        }],
    ]
    missing = sorted(set(required_fields) - set(df.columns))
    if missing:
        raise ValueError(f"Required input columns are missing: {missing}")

    # Prior authorization is represented as one three-category feature, rather
    # than putting two partially overlapping raw flags into the model.
    def map_auth_status(row):
        if row["prior_auth_required"] == False:  # noqa: E712
            return "Not_Required"
        if row["prior_auth_obtained"] == True:  # noqa: E712
            return "Obtained"
        return "Not_Obtained"

    df["prior_auth_status"] = df.apply(map_auth_status, axis=1)
    df["modifier_clean"] = df["modifier"].fillna("No_Modifier")
    df["claim_year"] = pd.to_numeric(df["claim_year"], errors="raise")
    df["denial_target"] = pd.to_numeric(df["denial_target"], errors="raise").astype(int)
    if not set(df["denial_target"].unique()).issubset({0, 1}):
        raise ValueError("denial_target must contain only 0 and 1")
    return df


def make_preprocessor(training_frame, feature_columns, for_neural_net=False):
    """Fit imputation/encoding using training data ONLY to prevent leakage."""
    numeric = training_frame[feature_columns].select_dtypes(include="number").columns.tolist()
    categorical = [name for name in feature_columns if name not in numeric]

    numerical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    # Neural networks require dense numerical arrays. Trees and linear models
    # can use sparse one-hot data, which is generally more memory-efficient.
    return ColumnTransformer(
        [("numeric", numerical_steps, numeric),
         ("categorical", categorical_steps, categorical)],
        sparse_threshold=0.0 if for_neural_net else 0.3,
    )


def calculate_metrics(label, truth, probability, n_train, n_test, extra=None):
    """All models use the SAME 0.50 classification cutoff on the 2024 test set."""
    prediction = (probability >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    result = {
        "Model": label,
        "Train claims": int(n_train),
        "Test claims": int(n_test),
        "Accuracy": accuracy_score(truth, prediction),
        "Precision": precision_score(truth, prediction, zero_division=0),
        "Recall": recall_score(truth, prediction, zero_division=0),
        "F1": f1_score(truth, prediction, zero_division=0),
        "ROC-AUC": roc_auc_score(truth, probability),
        "Average Precision": average_precision_score(truth, probability),
        "Brier score": brier_score_loss(truth, probability),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    if extra:
        result.update(extra)
    return result, prediction


def train_traditional_models(history, test, results, predictions):
    """Repeat the Logistic Regression, Random Forest and XGBoost baselines."""
    candidates = {
        # Linear baseline: simple and interpretable; can reveal whether
        # a more complex algorithm provides substantial added value.
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        # Bagging many trees captures interactions without requiring a linear
        # relationship between claim features and denial probability.
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=SEED, n_jobs=-1
        ),
        # Boosted trees sequentially correct previous trees' mistakes.
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            objective="binary:logistic", eval_metric="logloss",
            random_state=SEED, n_jobs=-1,
        ),
    }
    for name, estimator in candidates.items():
        # A Pipeline ensures that preprocessing is fitted on historical data
        # and applied unchanged to the 2024 claims.
        pipeline = Pipeline([
            ("preprocessing", make_preprocessor(history, FEATURES)),
            ("classifier", estimator),
        ])
        pipeline.fit(history[FEATURES], history["denial_target"])
        probability = pipeline.predict_proba(test[FEATURES])[:, 1]
        row, labels = calculate_metrics(
            name, test["denial_target"].to_numpy(), probability,
            len(history), len(test),
            extra={"Features": len(FEATURES), "Selected epochs": None},
        )
        results.append(row)
        predictions[f"{name} probability"] = probability
        predictions[f"{name} prediction"] = labels
        print(f"Finished {name}: F1={row['F1']:.4f}, AUC={row['ROC-AUC']:.4f}", flush=True)


class DenialMLP(nn.Module):
    """Two hidden layers: 64 ReLU units, dropout, then 32 ReLU units."""

    def __init__(self, input_dim):
        super().__init__()
        # input_dim is the number of columns AFTER one-hot encoding, not 11.
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),  # Disable a random 15% of inputs while training.
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),  # One raw logit per claim (denied vs non-denied).
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)


def train_mlp_one_epoch(model, optimizer, loss_function, x, y, rng):
    """One full pass through training records, updating weights per batch."""
    model.train()
    batch_indices = np.array_split(
        rng.permutation(len(y)), max(1, int(np.ceil(len(y) / 512)))
    )
    for indices in batch_indices:
        optimizer.zero_grad()  # Drop the last batch's accumulated gradients.
        logits = model(x[indices])
        loss = loss_function(logits, y[indices])
        loss.backward()  # Backpropagation calculates gradients for each weight.
        optimizer.step()  # Adam updates the weights to reduce future loss.


def make_mlp(input_dim):
    torch.manual_seed(SEED)
    model = DenialMLP(input_dim)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001, weight_decay=0.0001
    )
    # Stable binary cross-entropy: takes raw logits, not sigmoid probabilities.
    loss_function = nn.BCEWithLogitsLoss()
    return model, optimizer, loss_function


def mlp_probabilities(model, x):
    """Convert raw network logits to probabilities using sigmoid at inference."""
    model.eval()  # Disables dropout so predictions are deterministic.
    probabilities = []
    with torch.no_grad():  # Inference doesn't need training gradients.
        for batch in np.array_split(x, max(1, int(np.ceil(len(x) / 2048)))):
            logits = model(torch.from_numpy(batch))
            probabilities.append(torch.sigmoid(logits).numpy())
    return np.concatenate(probabilities)


def prepare_mlp_arrays(train, other, columns):
    preprocessor = make_preprocessor(train, columns, for_neural_net=True)
    # One-hot encoding expands categories such as payer and diagnosis codes
    # into multiple numerical columns before the MLP receives the data.
    x_train = preprocessor.fit_transform(train[columns]).astype(np.float32)
    x_other = preprocessor.transform(other[columns]).astype(np.float32)
    return x_train, x_other


def select_mlp_epochs(train_2021_22, validation_2023, features):
    """Select training duration using only 2023, never 2024."""
    x_train, x_valid = prepare_mlp_arrays(train_2021_22, validation_2023, features)
    y_train_np = train_2021_22["denial_target"].to_numpy()
    y_valid = validation_2023["denial_target"].to_numpy()
    x_tensor = torch.from_numpy(x_train)
    y_tensor = torch.tensor(y_train_np, dtype=torch.float32)

    model, optimizer, loss_function = make_mlp(x_train.shape[1])
    rng = np.random.default_rng(SEED)
    best_loss, best_epoch, non_improving_epochs = float("inf"), 1, 0
    history = []
    for epoch in range(1, 21):  # Limit candidate epochs to avoid overtraining.
        train_mlp_one_epoch(model, optimizer, loss_function, x_tensor, y_tensor, rng)
        valid_prob = mlp_probabilities(model, x_valid)
        valid_loss = log_loss(y_valid, np.clip(valid_prob, 1e-7, 1 - 1e-7))
        history.append({"epoch": epoch, "validation_logloss": valid_loss})
        # Early stopping uses held-out historical validation performance.
        if valid_loss < best_loss - 0.0001:
            best_loss, best_epoch, non_improving_epochs = valid_loss, epoch, 0
        else:
            non_improving_epochs += 1
        if non_improving_epochs >= 4:
            break
    return best_epoch, best_loss, pd.DataFrame(history)


def refit_and_predict_mlp(history, test, features, epochs):
    """Retrain on all 2021-2023 claims for the validated number of epochs."""
    x_train, x_test = prepare_mlp_arrays(history, test, features)
    x_tensor = torch.from_numpy(x_train)
    y_tensor = torch.tensor(history["denial_target"].to_numpy(), dtype=torch.float32)
    model, optimizer, loss_function = make_mlp(x_train.shape[1])
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        train_mlp_one_epoch(model, optimizer, loss_function, x_tensor, y_tensor, rng)
    return mlp_probabilities(model, x_test), x_train.shape[1]


def train_mlp_variants(train_2021_22, validation_2023, history, test,
                       results, predictions, output_dir):
    for name, columns in MLP_VARIANTS.items():
        # Ablation reveals how much the model depends on one dominant feature.
        epochs, validation_loss, log = select_mlp_epochs(
            train_2021_22, validation_2023, columns
        )
        variant_slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        log.to_csv(output_dir / f"{variant_slug}_validation.csv", index=False)
        probability, encoded_dimension = refit_and_predict_mlp(
            history, test, columns, epochs
        )
        row, labels = calculate_metrics(
            name, test["denial_target"].to_numpy(), probability,
            len(history), len(test),
            extra={
                "Features": len(columns),
                "Encoded inputs": encoded_dimension,
                "Selected epochs": epochs,
                "2023 validation log loss": validation_loss,
            },
        )
        results.append(row)
        predictions[f"{name} probability"] = probability
        predictions[f"{name} prediction"] = labels
        print(f"Finished {name}: epochs={epochs}, F1={row['F1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Four-model thesis comparison")
    parser.add_argument("--data", default="claims_model_draft.csv")
    parser.add_argument("--output", default="model_results")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    data = load_and_engineer(args.data)
    # Unlike the notebook's early exploratory random split, final results
    # preserve chronological order to test later claims (2024) realistically.
    early_train = data[data["claim_year"] <= 2022].copy()
    validation = data[data["claim_year"] == 2023].copy()
    history = data[data["claim_year"] < 2024].copy()
    test = data[data["claim_year"] == 2024].copy()
    if any(part.empty for part in (early_train, validation, history, test)):
        raise ValueError("Expected training years <=2022, validation 2023 and test 2024")

    results = []
    predictions = pd.DataFrame({
        "claim_id": test["claim_id"].values if "claim_id" in test else test.index,
        "denial_target": test["denial_target"].values,
    })
    train_traditional_models(history, test, results, predictions)
    train_mlp_variants(
        early_train, validation, history, test, results, predictions, output_dir
    )

    comparison = pd.DataFrame(results)
    comparison.to_csv(output_dir / "all_four_models_comparison.csv", index=False)
    predictions.to_csv(output_dir / "2024_test_predictions.csv", index=False)
    settings = {
        "synthetic_claims": True,
        "seed": SEED,
        "historical_train_years": "2021-2023",
        "mlp_selection_train_years": "2021-2022",
        "mlp_validation_year": 2023,
        "test_year": 2024,
        "classification_threshold": 0.5,
        "features": FEATURES,
        "model_settings": {
            "logistic_regression": {"max_iter": 1000},
            "random_forest": {"n_estimators": 100},
            "xgboost": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1},
            "mlp": {"hidden_layers": [64, 32], "dropout": 0.15,
                    "optimizer": "Adam", "learning_rate": 0.001,
                    "weight_decay": 0.0001, "batch_size_approximately": 512,
                    "max_selection_epochs": 20, "patience": 4},
        },
    }
    (output_dir / "experiment_settings.json").write_text(json.dumps(settings, indent=2))
    print("\n2024 TEST COMPARISON")
    print(comparison[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Average Precision"]].round(4).to_string(index=False))
    print(f"\nOutputs saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
