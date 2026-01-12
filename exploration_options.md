# Exploration Options

## Current Best Scores
| Model | CV RMSE | LB RMSE |
|-------|---------|---------|
| Linear Regression | 8.89 | 8.87 |
| Random Forest (tuned) | 8.95 | 8.91 |
| XGBoost (defaults) | 8.82 | 8.78 |
| XGBoost + clipping | 8.82 | 8.78445 |
| XGBoost + LR feature | 8.76 | 8.72136 |
| XGBoost + LR + sleep features | 8.76 | 8.72012 |
| XGBoost tuned (lr=0.1, n_est=1000, depth=5) | 8.74 | 8.70191 |
| XGB + LightGBM 50/50 blend | - | 8.69561 |
| XGB + LightGBM hill climb | - | 8.69504 |
| XGB + LightGBM RidgeCV | - | 8.69500 |
| XGB + LGB + CatBoost + TabM RidgeCV | - | 8.69292 |
| XGB + LGB + TabM RidgeCV | - | 8.69272 |
| XGB native cat + LGB + TabM RidgeCV | - | 8.68830 |
| XGB + XGB native + LGB + TabM RidgeCV | - | 8.68739 |
| XGB tuned + XGB native + LGB + TabM RidgeCV | 8.665 | 8.61646 |
| + target encoding + leakage fix | 8.858 | 8.61458 |
| **+ LGB leakage fix + target enc** | - | **8.61510** |

---

## To Explore

### Residual Analysis
- [x] Check which categorical groups have highest errors - little variance (~6.8-7.0)
- [x] Check which numerical ranges have highest errors - high variance found
- [x] Understand where model is making mistakes - struggles with low-performing students
- [ ] Explore feature binning

### Feature Engineering - Original Ideas
- [x] `study_hours * class_attendance` (interaction) - hurt LB
- [x] `study_hours ** 2` (diminishing returns?) - hurt LB
- [x] `study_hours * sleep_hours` - hurt LB
- [x] `sleep_hours * sleep_quality_encoded` - no improvement
- [x] `study_hours / sleep_hours` (balance ratio) - no improvement
- [ ] Try removing weak features (course, exam_difficulty, gender, internet_access, age)

### Feature Engineering - Synthetic Data Strategies
- [x] Target encoding (OOF) - encode categoricals by target mean - minimal improvement (8.61458)
- [ ] Frequency encoding - encode by category frequency
- [ ] Statistical aggregations - group by categorical, compute stats on numerics
- [ ] Combination/interaction encoding - combine categoricals, then target encode
- [ ] Residual features - use LR residuals as feature
- [ ] Numeric binning + encoding - bin numerics, then target encode

### Feature Engineering - From Residual Analysis
Model struggles with low-performing students. Try:
- [x] `low_effort` flag - didn't help (8.70401)
- [x] `potential_ace` flag - didn't help
- [ ] `log_study_hours`: `np.log1p(study_hours)` - compress range for low values
- [ ] Binned features for study_hours, class_attendance, sleep_hours

### High Error Analysis Findings
- Over-predicted cases: very low effort (0.33 study, 53% attend) - model too optimistic
- Under-predicted cases: moderate effort (3.7 study, 74% attend) - model too pessimistic
- Model is conservative, doesn't predict extremes well
- LR and XGB errors correlated 0.98 - both fail on same cases
- Explicit flags don't help - XGBoost already finds these patterns
- Distribution comparison: high-error cases attend more but study less
- study_hours * class_attendance showed signal but hurt LB (8.70683)
- Decision tree to predict errors: only lr_preds (64%) matters, couldn't isolate high-error cases
- Only 2% of cases have high error (>20) - too rare to engineer for
- Categorical breakdown: no significant variation
- **Conclusion: High-error cases are random noise, not a pattern. Move to different algorithms.**

### Prediction Clipping
- [x] Test clipping to 0-100 - LB improved 8.78498 → 8.78445 (+0.00053)
- [x] Keep clipping in final pipeline

### Explore Over-100 Predictions
- [ ] Analyze the 960 "super student" predictions
- [ ] What features do they have in common?

### XGBoost Tuning
- [x] Lower learning_rate (0.1) with more n_estimators (1000) - improved LB to 8.70
- [x] Adjust max_depth (5) - helped
- [ ] Try reg_alpha and reg_lambda
- [ ] Try even lower learning_rate (0.05) with more estimators

### Alternative Approaches (Priority - to close 0.20 gap)
- [x] **LightGBM** - similar CV to XGBoost (~8.75)
- [x] **Blend XGB + LightGBM** - 50/50 blend improved LB to 8.69561
- [x] **CatBoost** - CV 8.75, 3-way blend hurt LB (8.70165), RidgeCV blend also hurt (coef=0.095, LB 8.69579)
- [x] **Original dataset** - found, but synthetic train has identical distribution - won't help
- [x] Optimize blend weights - done via hill climbing
- [x] XGBoost Option B: native categorical support - improved blend to 8.68830
- [ ] LightGBM native categorical - LGB also supports it, could add diversity like XGB native did
- [ ] Test dropping LightGBM from blend - coefficient went negative after XGB tuning
- [ ] Tune LightGBM - similar params to XGB (lower LR, more estimators)
- [ ] Re-try CatBoost in 5-model blend - with 4 models working, might help now

### To reach 8.4 (gap: 0.216)

**Multi-level stacking**
- [ ] Level 2 stacking - train new XGB/LGB on Level 1 OOF predictions

**More diverse models**
- [ ] ExtraTrees - different splitting strategy than RF
- [ ] KNN Regressor - completely different paradigm
- [ ] ElasticNet - linear with L1+L2 regularization
- [ ] SVR - support vector regression

**Target transformation**
- [ ] np.log1p(exam_score) - train models, np.expm1() predictions

**Pseudo-labeling**
- [ ] Use high-confidence test predictions as additional training data

**Seed averaging**
- [ ] Average predictions from models with different random seeds
- [ ] Try 10-fold instead of 5-fold CV

**Research**
- [ ] Check Kaggle discussion forums for competition insights

---

### Advanced Techniques (completed)
- [x] Advanced stacking - RidgeCV on OOF predictions - same as hill climb (8.69500)
- [x] Hill climbing - optimize blend weights with scipy.optimize - improved to 8.69504 (XGB=0.61, LGB=0.39)
- [x] XGBoost hyperparameter tuning - improved blend to 8.61646

### Low Priority (save for later)
- [x] Neural network (TabM) - negative coefficient but improved blend to 8.69292
- [ ] Entity embeddings for categoricals

### Stacking / Meta-Learning
- [x] LR predictions as feature for XGBoost - LB improved to 8.72136
- [ ] Try LR in blend instead of stacked feature - compare approaches
- [ ] Fix potential data leakage: use out-of-fold (OOF) predictions for proper CV
- [ ] Try adding RF predictions as feature too

---

## Completed

### EDA
- [x] Checked distributions of categorical features
- [x] Identified strong ordinal features: sleep_quality (~11pt spread), facility_rating (~9pt), study_method (~11pt)
- [x] Identified weak features: course, exam_difficulty, gender, internet_access, age

### Encoding
- [x] Ordinal encoding for sleep_quality, facility_rating
- [x] One-hot encoding for other categoricals
- [x] Built ColumnTransformer pipeline

### Model Experiments
- [x] Linear Regression baseline
- [x] Random Forest - learned about overfitting (train/CV gap)
- [x] Tuned RF: max_depth=15, min_samples_leaf=25
- [x] XGBoost defaults - best so far

### Validation
- [x] Confirmed CV matches LB for all models
- [x] 5-fold CV with random_state=123

---

## Key Learnings
1. Strong linear relationship with study_hours (0.76 correlation)
2. Default RF overfits badly (gap of 5.7)
3. XGBoost defaults have good regularization (gap of 0.13)
4. Simple Linear Regression is competitive on this dataset
5. fit_transform on train, transform on test (not fit_transform on both!)
6. Model struggles most with low-performing students (low study_hours, low sleep, low scores)
7. 960 predictions over 100, 322 predictions under 19 - clipping may help
8. LR predictions as feature must be OOF to avoid leakage
9. Target encoding must be done per-fold in CV, then full data for test
10. After fixing leakage: LGB coefficient flipped negative→positive, TabM took over correction role
11. XGB native categorical (coef ~1.0) dominates the blend

## Residual Analysis Findings
- Categorical features: tight error variance (~6.8-7.0) - not much differentiation
- Numeric features: high error variance - opportunity for improvement
- Highest errors at:
  - study_hours = 0.46 (error: 25.2)
  - class_attendance = 56.54, ~94+ (error: 18.6)
  - sleep_hours = 4.41 (error: 15.9)
  - exam_score = 20-23 range (error: 16.5)
