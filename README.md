# Diabetes Prediction Using Python

A supervised machine-learning exercise using the Pima Indians Diabetes dataset. The project prepares tabular medical attributes, trains four classification models, compares their test-set metrics, and visualizes selected feature distributions.

> **Educational use only:** This project is not a medical device, diagnostic tool, or substitute for assessment by a qualified healthcare professional. Predictions must not be used to diagnose or treat anyone.

## Problem and objective

Explore whether the dataset's recorded attributes can be used to classify the dataset's binary `Outcome` label. The work focuses on preprocessing, model comparison, and communicating evaluation results.

## Workflow

1. Load the CSV dataset.
2. Replace zero values in selected medical measurement columns with missing values.
3. Impute those values using column medians.
4. Separate predictors and the `Outcome` target.
5. Create a stratified 80/20 train/test split.
6. Standardize features using a scaler fitted on the training set.
7. Train Logistic Regression, K-Nearest Neighbors, Decision Tree, and Gaussian Naive Bayes.
8. Compare accuracy, precision, recall, F1-score, confusion matrix, and classification report.
9. Plot outcome distribution, feature histograms, boxplots, a correlation view, and a Glucose-versus-BMI scatter plot.

## Technology stack

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn

## Dataset

The repository includes `diabetes_preprocessed_sample.csv`. The script reads this file relative to its own location, so no machine-specific Windows path is required.

The project is based on the Pima Indians Diabetes dataset. See the [Kaggle dataset page](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) for dataset background and provenance.

## Run locally

```bash
git clone https://github.com/SonuKumar-suman09/Predictive-Analytics-Project-Diabetes-Prediction-using-Python.git
cd Predictive-Analytics-Project-Diabetes-Prediction-using-Python

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python "diabetes prediction"
```

The script prints the evaluation reports and opens the visualizations using Matplotlib.

## Repository contents

```text
├── diabetes prediction
├── diabetes_preprocessed_sample.csv
├── requirements.txt
└── README.md
```

## Evaluation and interpretation

The test set is stratified to preserve the class distribution. Precision, recall, and F1-score are reported alongside accuracy because class-wise performance matters. Results depend on the dataset and split; no performance guarantee is implied.

## Screenshots and demo

No screenshot assets or verified live deployment are currently included. Add genuine output charts under `screenshots/` and link a demo after one is published.

## Author

**Sonu Kumar Suman** · [GitHub](https://github.com/SonuKumar-suman09) · [Portfolio](https://sonu123.vercel.app/)
