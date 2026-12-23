# Student-Performance-Prediction

## The assignment

Practice supervised classification with scikit-learn in three parts:

- **Part A:** train a Decision Tree on the PlayTennis dataset
- **Part B:** compare it with K-Nearest Neighbors (KNN)
- **Part C:** apply a Decision Tree to a real dataset from the UCI repository

## How I solved it

### Parts A and B: PlayTennis (`play_tennis.py`)

1. Encoded the text features as numbers: label encoding for the Decision Tree
   and one-hot encoding for KNN.
2. Trained a Decision Tree using entropy, and a KNN model with K = 3.
3. Let the user enter a new day, then showed its three nearest neighbors and
   the majority vote. I checked one prediction by hand.

The Decision Tree scored 100% and KNN scored 71.43%. Both were measured on the
same 14 rows used for training, so they do not show performance on new data.

### Part C: Student performance (`student_performance.py`)

1. Used 395 student records and labeled a final grade of 10 or higher as Pass.
2. Removed all grade columns (G1, G2, G3). Keeping them would leak the answer
   to the model.
3. Selected 13 features, such as study time, absences, and past failures.
4. Split the data 80/20, keeping the same Pass/Fail ratio in both parts.
5. Trained a Decision Tree with entropy and a maximum depth of 5.

## Results (Part C)

| Class | Precision | Recall | F1-score |
| --- | --- | --- | --- |
| Fail | 0.47 | 0.31 | 0.37 |
| Pass | 0.71 | 0.83 | 0.77 |

- Accuracy was 65.8%. Always predicting "Pass" would give 67.1%, so accuracy
  alone is misleading here.
- The model missed many failing students, likely because the data has 265 Pass
  records and only 130 Fail records.
- The most important features were past failures, absences, and free time.

**Next steps:** try class weighting and compare other models.

## Run

    pip install pandas scikit-learn matplotlib
    python student_performance.py
    python play_tennis.py

## Data

Student Performance dataset, UCI Machine Learning Repository (P. Cortez).

## Author

Sondos Hammad.
Artificial Intelligence course project, Birzeit University, 2026.
