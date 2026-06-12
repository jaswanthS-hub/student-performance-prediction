# Student Performance Prediction

Machine Learning project that predicts student final grades (G3) using academic and demographic features.

## Models Used

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

## Results

### With G2

| Model | MAE | R² |
|---------|---------|---------|
| Linear Regression | 1.126 | 0.849 |
| Decision Tree | 1.139 | 0.795 |
| Random Forest | 0.961 | 0.876 |

Best Model: Random Forest

### Without G2

| Model | MAE | R² |
|---------|---------|---------|
| Linear Regression | 1.566 | 0.679 |
| Decision Tree | 1.759 | 0.531 |
| Random Forest | 1.708 | 0.559 |

Best Model: Linear Regression

## Key Findings

- G2 is the most important predictor.
- G1 is the second most important predictor.
- Removing G2 significantly reduces prediction accuracy.
- Removing both G1 and G2 causes prediction performance to collapse.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn