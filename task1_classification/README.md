# Task 1: Iris Classification

Predicts the species of an iris flower (setosa, versicolor, virginica) from its 4 measurements, using Logistic Regression and a Decision Tree.

## What I did
- Loaded the Iris dataset (150 rows) with Pandas
- Made a pairplot to explore the data
- Split the data 80/20 (120 train, 30 test)
- Scaled the features with `StandardScaler`
- Trained Logistic Regression and Decision Tree models
- Measured accuracy, precision, recall and F1
- Plotted confusion matrices and decision boundaries

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |

Both models got 28 of 30 test flowers right. Setosa was perfect. The only 2 errors were versicolor and virginica mixed up, because their sizes overlap.

## How to run
Open `classification.ipynb` in Google Colab or Jupyter and run all cells.

**Libraries:** pandas, numpy, scikit-learn, seaborn, matplotlib
