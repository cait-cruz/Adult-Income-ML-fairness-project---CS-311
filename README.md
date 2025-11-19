# Adult Income ML Fairness Project

This project analyzes the Adult Income dataset from the UCI Machine Learning Repository to explore fairness, bias, and model performance in machine learning.

## What the Program Does

- Loads the Adult Income dataset using `fetch_openml("adult", version=2)`
- Cleans the data and removes missing values
- Splits the dataset into:
  - 60% training
  - 20% validation
  - 20% test
- Trains two machine learning models:
  - Logistic Regression  
  - Decision Tree Classifier
- Evaluates model performance using:
  - Accuracy  
  - Precision  
  - Recall  
  - F1-score  
  - Confusion matrix
- Performs a fairness check by comparing recall for the ">50K" income class across male vs. female groups

## Features

- Full preprocessing pipeline (one-hot encoding + scaling)
- Model comparison on both validation and test sets
- Group fairness evaluation for income prediction

## Files

- `assignment3.py` — main script containing all data processing, models, evaluation, and fairness analysis
