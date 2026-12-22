# Task 1 - Iris Flower Classification

## Objective
Train machine learning classifiers to predict the species of an iris flower (Setosa, Versicolor, Virginica) from its sepal and petal measurements.

## Dataset
Built into scikit-learn (`sklearn.datasets.load_iris()`): 150 samples, 4 numeric features, 3 balanced classes (50 each).

## Approach
1. Exploratory data analysis: shape, dtypes, null check, descriptive statistics
2. Visualisations: pairplot by species, box plots per feature
3. Feature discussion: which features separate the species best
4. 80/20 stratified train/test split
5. Models trained: Logistic Regression, K-Nearest Neighbours, Decision Tree, Random Forest
6. Evaluation: accuracy, 5-fold cross-validation, confusion matrix, classification report

## Results
| Model | Test Accuracy | 5-Fold CV Accuracy |
|-------|---------------|--------------------|
| Logistic Regression | 0.9667 | 0.9667 |
| KNN | 1.0000 | 0.9667 |
| Decision Tree | 0.9333 | 0.9533 |
| Random Forest | 0.9000 | 0.9467 |

**Best model:** Logistic Regression. It ties KNN for the best cross-validated accuracy (96.7%) and is faster and easier to interpret. KNN's perfect test score came from a small 30-sample test split, so cross-validation is a fairer comparison.

## Key Insights
- Petal length and petal width separate the species best; sepal width overlaps the most.
- Setosa is classified perfectly by every model.
- All errors are Versicolor/Virginica mix-ups, because their petal measurements overlap slightly.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook iris_classification.ipynb
```

## Demo
LinkedIn demo video: https://lnkd.in/p/dzyHnnfK