# Road Accident Severity Prediction

Predicting road accident severity with **Logistic Regression**, **K-Nearest Neighbours (KNN)** and **Random Forest**, built in a Jupyter Notebook.

## Overview

Road crashes cause deaths, injuries and economic loss. This project trains and compares three machine learning models that predict accident severity from recorded conditions such as road, weather, light and time. It also shows which factors matter most.

## Dataset

- **Name:** Road Accident Severity in India (Kaggle, by WARNER)
- **File:** `Road.csv`
- **Target column:** `Accident_severity`
- The classes are imbalanced: most accidents belong to the less severe class.

> Download the dataset from Kaggle and place `Road.csv` in the same folder as the notebook. The data is not included in this repository.

## Project workflow

1. **Load** the CSV and drop rows with no target value.
2. **Explore** with charts (severity distribution, optional hour/weekday/weather).
3. **Clean** by dropping columns with more than 40% missing values, ID columns and high-cardinality text columns.
4. **Preprocess** with median/mode imputation, `StandardScaler` for numbers and `OneHotEncoder` for categories, inside a scikit-learn `Pipeline`.
5. **Split** into 80% train and 20% test (stratified, `random_state=42`).
6. **Train** Logistic Regression, KNN (k=7) and Random Forest (200 trees).
7. **Evaluate** with accuracy, macro and weighted F1, classification reports, a confusion matrix and Random Forest feature importance.

## Repository structure

```
.
├── road_accident_jupyter.ipynb   # main notebook
├── Road.csv                      # dataset (download from Kaggle)
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
jupyter notebook
```

Open `road_accident_jupyter.ipynb`, check the settings in Step 1 (`CSV_PATH`, `TARGET`), and run the cells from top to bottom.

## Results

Fill this in after running the notebook.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | | |
| KNN | | |
| Random Forest | | |

**Best model:**
**Top 3 important features:**

## Limitations

- Uses one dataset from one region.
- Class imbalance makes serious accidents harder to predict.
- Hyperparameters are not tuned.
- Some columns may only be known after an accident (possible target leakage) and should be reviewed.
- Feature importance shows association, not cause and effect.

## Future work

- Hyperparameter tuning with cross-validation
- Oversampling (SMOTE) and boosting models
- Testing on additional datasets

## Author

[Your name] · [Course / University]

## License

Add a license of your choice (for example MIT).
