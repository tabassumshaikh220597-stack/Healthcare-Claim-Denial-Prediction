# Healthcare Claim Denial Risk Prediction — Reproducibility Package

This repository demonstrates models evaluated on a **synthetic** healthcare claims dataset. It does not validate the approach on real UAE payer claims.

## Structure

- `notebooks/01_Dataset_Understanding.ipynb`: raw claims exploration, pending-claim exclusion, binary target construction, processed CSV export.
- `notebooks/02_Model_Training_and_Evaluation.ipynb`: Logistic Regression, Random Forest, XGBoost, PyTorch MLP, evaluation, MLP ablations.
- `scripts/RCM_4_Models_Annotated.py`: command-line modelling implementation.
- `data/raw/`: ORIGINAL INPUT FILES MUST BE ADDED BY THE PROJECT OWNER (not supplied here).
- `data/processed/claims_model_draft.csv`: the already-produced 111,512-row synthetic modelling dataset.
- `results/`: previously generated comparison results, and newly generated results on execution.
- `charts/`: selected plots illustrating research findings.

## Requirements

Python 3.10+ is recommended. From a terminal in the project directory:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m notebook
```

If using a Jupyter installation already running, select a kernel with the packages installed. To install PyTorch from inside that kernel, `%pip install torch` followed by kernel restart is an option.

## Run order

1. Copy your raw data into `data/raw/`, with the three expected file names unchanged.
2. Start Jupyter in this project directory; open `notebooks/01_Dataset_Understanding.ipynb` and execute the analysis. It saves `data/processed/claims_model_draft.csv`.
3. Open `notebooks/02_Model_Training_and_Evaluation.ipynb` and execute the modelling sections in order. It writes metrics into `results/`.
4. To run the equivalent standalone training implementation instead, from the project root use:

```bash
python scripts/RCM_4_Models_Annotated.py --data data/processed/claims_model_draft.csv --output results
```

5. Verify the dataset and project inputs using `python scripts/check_project.py`.

**Note:** The notebook outputs may change slightly between package versions and machines. Compare reproduced metrics with thesis-reported results, including the distinction between untuned and tuned Random Forest and the rule-based baseline.

## What the code should produce

- Dataset: 111,512 resolved claims; 95,444 historical training claims and 16,068 test claims from 2024.
- Four modelling methods: Logistic Regression, Random Forest, XGBoost and MLP.
- MLP ablation with and without documentation completeness.

## Sharing and academic integrity

- Publish code and the synthetic dataset only after checking the dataset's licensing and whether all material may be redistributed.
- Do not upload identifiable patient data, credentials, real client files, or private Windows user paths.
- The raw dataset is not bundled here. Do not claim that raw-to-processed reproducibility has been checked until Notebook 1 is executed against your original files.
- No GitHub repository or access permissions have been created or tested by the assistant. Verify public/unlisted access in a private/incognito browser window.
