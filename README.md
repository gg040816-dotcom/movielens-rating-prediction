# Predicting Positive Movie Ratings (MovieLens 1M)

Team project for BA810 Supervised Machine Learning at Boston University (Questrom M.S. in Business Analytics, Fall 2026).

## Question
A streaming platform wants to recommend movies people will like. We asked: can we predict whether a user will rate a movie 4–5 stars (positive) or 1–3 stars, and which signals matter most: who the viewer is, what the movie is, or past rating behavior?

## Data
[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) from GroupLens Research: 1,000,209 ratings from 6,040 users on 3,883 movies (2000–2003). 57.5% of ratings are positive.

The data is not included in this repo. Download it from GroupLens to run the notebook.

## Approach
- **Time-based split:** each user's earliest 70% of ratings for training, the next 15% for validation and the last 15% for test, so models predict a viewer's later ratings from earlier ones
- **Three feature sets:** demographics only; + movie attributes (genre, release year, movie age); + rating history (each user's and movie's average rating and count, built from training data only)
- **Models:** logistic regression (L1/L2), pruned decision tree, random forest, gradient boosting, soft voting, linear and RBF SVM, KNN and Naive Bayes. Most models were tuned with `RandomizedSearchCV` and grouped 5-fold CV by user. Slower models (KNN, RBF SVC) were fit on samples, and RBF SVC used successive halving (`HalvingRandomSearchCV`)
- **Evaluation:** validation set to compare models, test set opened once at the end, user-level bootstrap confidence intervals, a cost-based decision threshold and precision at top 5

## Key Findings
- **Rating history matters far more than demographics.** Demographics alone barely beat guessing (best test ROC-AUC 0.556). Adding user and movie rating history brings the top models to about 0.78.
- **A simple model may be enough.** The top six models are within 0.0014 ROC-AUC on test (gradient boosting 0.782, logistic regression 0.781), and their 95% bootstrap intervals overlap.
- **The threshold matters more than the model.** If a bad recommendation costs 3x a missed good one, moving the threshold from 0.5 to about 0.76 cuts the cost of mistakes by about 32% on test and raises precision from 0.69 to 0.83.
- **A "highest-rated" list is a strong baseline for ranking.** Gradient boosting got 71.2% of each user's top 5 right vs. 57.7% for random picks, but ranking by movie average came within 0.15 percentage points of the best model.
- **Limitations:** old data (90% from 2000), self-selected ratings and no cold-start users. History features were precomputed before cross-validation, so some leakage was possible during hyperparameter tuning. Validation and test features use training data only, but because users have different cutoff dates, a movie average can include another user's later rating.

## My Contributions
- Built the shared tuning template (`run_model()`) and 1,000-user tuning sample that the whole team used, so every model was tuned and compared the same way
- Tuned and analyzed random forest, gradient boosting and a soft-voting ensemble
- Ran the final one-time test of every locked model, with user-level bootstrap confidence intervals and feature importance
- Found a leave-one-out problem in the history features and changed them to other-fold averages
- Reviewed teammates' EDA and grouped CV check, logistic regression and decision tree, and cost-based threshold

## Tools
Python (pandas, NumPy, scikit-learn, statsmodels, Matplotlib, seaborn), Google Colab

## Files
- `MovieLens_Master_Notebook.ipynb`: full team notebook (sections 0–20)
- `BA810_TeamA1-11_MovieLens_Notebook.pdf`: PDF export of the notebook, in case GitHub does not display the `.ipynb`

## Team
Team A1-11: Jenniffer Hierro Cruz, Shihan (Sienna) Huang, Dhruv Shah, Paula Vasques
