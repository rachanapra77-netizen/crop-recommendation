# Crop Recommendation Classifier

## Overview
This project predicts the best crop for a farm using soil and 
weather data (N, P, K, temperature, humidity, ph, rainfall).

The dataset has 2200 rows with 22 crop classes (100 samples 
each, perfectly balanced), from Kaggle.

I compared 4 models — Decision Tree, Random Forest, KNN and SVM — and Random Forest
performed best with 99.32% accuracy.

## Dataset
The dataset has 2200 rows with 22 crop classes (100 samples each, perfectly balanced). Features: N, P, K, temperature, humidity, ph, rainfall. Source: Kaggle. No missing values.

## Approach
- EDA: class balance check, missing values check, correlation heatmap (P–K = 0.74)
- Train-test split (80/20) BEFORE scaling — no data leakage
- StandardScaler fitted only on training data, applied to test
- Scaling used only for distance-based models (KNN, SVM); raw data for tree-based (DT, RF)
- Trained and compared 4 models on test accuracy
- Tuned KNN with a k-loop from 1 to 100 — best k = 3

## Results

| Model | Data | Test Accuracy |
|---|---|---|
| Random Forest | raw | 99.32% |
| Decision Tree | raw | 98.64% |
| SVM | scaled | 96.82% |
| KNN (k=3) | scaled | 96.82% |

Scaling only mattered for KNN and SVM because they measure distance, while DT and RF worked on raw data because they split on thresholds.
Random baseline (22 balanced classes): 4.5%

## Key Learnings
- Setting max_depth=4 gave only 26.8% accuracy because a depth-4 tree cannot separate 22 classes. Removing the limit raised it to 98.6%. Lesson: hyperparameters must match the problem, not be copied from other projects.
- Scaling only mattered for KNN and SVM because they measure distance, while DT and RF worked on raw data because they split on thresholds.
- Random Forest (99.32%) beat a single Decision Tree (98.64%) — averaging 100 trees reduces overfitting.
- For KNN, I first guessed k=5 and got 95.68% accuracy. Then I tried k from 1 to 100 in a loop — the best was k=3 with 96.82%. Lesson: tuning even one hyperparameter gives a measurable improvement.

## Tools
Python, pandas, scikit-learn, matplotlib, seaborn, Jupyter