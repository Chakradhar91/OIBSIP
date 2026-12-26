# Task 3 - Car Price Prediction with Machine Learning

**Intern:** Kallagunta Chakradhar Reddy

**Track:** Data Science

## Objective
Predict the selling price of a used car from its age, kilometres driven, fuel type, transmission, seller type, owner history and brand.

## Dataset
CarDekho used-car data from Kaggle ("Vehicle dataset from CarDekho"): 4,340 listings, 8 columns. After removing 763 duplicate rows, 3,577 cars were used.

## Approach
1. Data cleaning: checked nulls (none), removed duplicates, tidied category text.
2. Feature engineering: car age from the year column; brand from the car name column.
3. EDA: price distribution (raw and log), price vs fuel type box plot, price vs car age scatter plot, correlation heatmap.
4. Encoding: one-hot encoding for categorical columns.
5. Models trained on log(price): Linear Regression, Random Forest, Gradient Boosting (plus tuned versions).
6. Evaluation: MAE, RMSE, R2 on a 20% test set, plus 5-fold cross-validation.
7. Feature importance chart for the best model.

## Results

| Model | MAE (Rs) | RMSE (Rs) | R2 (Rs) | R2 (log price) | 5-fold CV R2 (log) |
|---|---|---|---|---|---|
| Linear Regression | 144,700 | 287,533 | 0.743 | 0.783 | 0.767 |
| Random Forest | 148,752 | 350,600 | 0.618 | 0.762 | 0.747 |
| Random Forest (tuned) | 150,879 | 362,216 | 0.593 | 0.769 | 0.754 |
| Gradient Boosting | 148,481 | 361,742 | 0.594 | 0.776 | 0.781 |
| **Gradient Boosting (tuned)** | **140,910** | 353,548 | 0.612 | **0.799** | **0.795** |

**Best model:** Gradient Boosting (tuned), with the lowest MAE and the best, most stable cross-validation score.

## Key Insights
- Car age is by far the most important feature for price, followed by diesel fuel, manual transmission and km driven.
- Manual and older cars sell for less; diesel cars sell for more.
- Linear Regression has a lower RMSE because it makes fewer very large errors on expensive cars.

## Limitations
No engine size, power or variant details, and few luxury cars, so very expensive cars are predicted less accurately.

## Demo
LinkedIn demo video: https://lnkd.in/p/dv42TjW2

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook car_price_prediction.ipynb
```
The dataset file `CAR DETAILS FROM CAR DEKHO.csv` is included in this folder.