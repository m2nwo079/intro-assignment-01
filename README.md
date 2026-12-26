# IAI Lab Intro Assignment 01

Comparing Classifiers on Dry Bean and the Effect of Training Data Size

This repository compares four classifiers (a most-frequent Dummy baseline, logistic regression, random forest, and a PyTorch MLP with a hand-written training loop) on the UCI Dry Bean dataset, analyzes their errors, and examines how the amount of training data affects which model performs best.

## Dataset

- [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset): 16 shape features, 7 bean classes
- Downloaded automatically with `ucimlrepo` on first run and cached at `data/dry_bean.csv`
- Exact duplicate rows are dropped before splitting to prevent leakage (13,611 → 13,543 samples)

## Experiment setup

- **Split**: stratified train / validation / test = 60 / 20 / 20 with a fixed seed (42). The split indices are saved to `splits/split.npz` and reused by every experiment.
- **Preprocessing**: `StandardScaler` and `LabelEncoder` are fit on the training data only (including each subsampled training set in the data size experiment).
- **Model selection**: all comparisons are made on the validation set. The test set is held out until every setting is fixed.
- **Metrics**: macro-F1 and accuracy.

## Setup

Tested with Python 3.12 on macOS.

```bash
git clone https://github.com/m2nwo079/intro-assignment-01.git
cd intro-assignment-01
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Open the notebooks in VS Code or Jupyter, select the `.venv` kernel, and run them in order (`01` → `04`). Each notebook sets the project root as its working directory, so it can be run from either the repository root or the `notebooks/` folder.

The dataset and split files are created automatically on the first run. Running the notebooks again reuses the same cached data and split, so results are reproducible.

## Configuration

All settings live in `config.yaml`:

- `data`: UCI dataset id, target column, cache path
- `split`: split ratios, seed, save path
- `models`: hyperparameters for each model
- `data_size`: training data fractions and repeat seeds for Task 4
