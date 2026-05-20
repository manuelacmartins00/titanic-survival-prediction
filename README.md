# Titanic Survival Prediction

Binary classification task to predict passenger survival on the Titanic. The analysis covers the full ML workflow: data cleaning, feature engineering, model training, and comparison of four classification algorithms in R.

## Objective

> Which factors most influence a passenger's probability of survival?

## Dataset

[Kaggle Titanic Dataset](https://www.kaggle.com/competitions/titanic/data) — 891 passengers with features such as age, sex, ticket class, and family size.

> Place `train.csv` (from Kaggle) in the project root before running the script.

## Methodology

1. **Data Cleaning**
   - Removed low-information columns (`PassengerId`, `Name`, `Ticket`, `Cabin`)
   - Imputed missing `Age` values with group median
   - Replaced the 2 missing `Embarked` values with the mode
   - Encoded categorical variables as factors

2. **Feature Engineering**
   - Extracted title from passenger name
   - Created `FamilySize` from `SibSp` + `Parch`

3. **Models Compared**

| Model | Library |
|-------|---------|
| Decision Tree | `rpart` |
| Random Forest | `randomForest` |
| Support Vector Machine | `e1071` |
| Neural Network | `nnet` |

4. **Evaluation:** Accuracy, Precision, Recall, F1, AUC-ROC via `caret` and `pROC`

## Key Findings

- **Sex** was the most important predictor (women had significantly higher survival rates)
- **Pclass** strongly correlated with survival (1st class passengers survived more)
- Random Forest achieved the best overall performance

## Tech Stack

- **R** 4.x
- `caret`, `rpart`, `randomForest`, `e1071`, `nnet`
- `ggplot2`, `pROC`, `dplyr`

## Usage

```r
# Install required packages (first time only)
install.packages(c("caret", "rpart", "randomForest", "e1071",
                   "nnet", "dplyr", "fastDummies", "vip"))

# Run the analysis
source("Titanic_analysis.R")
```

## Author

Manuel Martins
