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
| + target encoding + leakage fix (XGB only) | 8.858 | 8.61458 |
| + KNN (5 features, k=100, coef=-0.024) | 8.658 | 8.61454 |
| **+ manual linear formula as feature** | - | **8.61303** |

---

## Current Best Configuration (LB: 8.61303)

### Model Details
| Notebook | OOF RMSE | LR Feature | Target Encoding | Feature Count |
|----------|----------|------------|-----------------|---------------|
| XGB (encoded) | 8.8578 | OOF (proper) | OOF (proper) | ~32 |
| XGB (native) | 8.6653 | OOF (proper) | OOF (proper) | ~19 |
| LGB | 8.7498 | Leaky (all data) | None | 24 |
| TabM | 8.8704 | None | None | 21 |
| KNN | 8.9493 | OOF (proper) | None | 5 (num + lr_preds) |

### RidgeCV Blend Coefficients: `[0.118, 1.118, -0.122, -0.089, -0.024]`
- XGB encoded: 0.118 (minor contributor)
- XGB native: **1.118** (dominant model)
- LGB: -0.122 (error corrector)
- TabM: -0.089 (error corrector)
- KNN: -0.024 (minor error corrector)

### Key Configuration Insights
1. **LGB is intentionally "leaky"** - LR fitted on all data before CV. This gave best LB.
2. **XGB models have proper OOF** - Both generate OOF LR and target encoding inside CV loop.
3. **TabM is intentionally simple** - 21 base features only, provides model diversity.
4. **Negative coefficients work** - LGB and TabM act as error correctors despite individual higher RMSE.
5. **Model diversity matters** - Different feature sets per model improves blend.

---

## To Explore (Ranked by Expected Impact)

### TIER 1: High Impact (likely to improve LB)

**1. Tune LightGBM** - LGB is underperforming (8.75 vs XGB's 8.67), room for improvement
- [ ] Match XGB params: n_estimators=2500, learning_rate=0.04, max_depth=5
- [x] ~~Add target encoding to LGB~~ - tried, made score worse (CV-LB inversion)
- [x] Keep leaky LR - confirmed, this works best for LGB

**2. Multi-level Stacking** - Learn meta-learning techniques
- [ ] Level 2 stacking - train new XGB on Level 1 OOF predictions
- [ ] Use all 4 OOF arrays as features for meta-model

**3. Try 10-fold CV** - More stable estimates, better generalization
- [ ] Increase from 5-fold to 10-fold for all models

### TIER 2: Medium Impact (worth trying)

**4. More Diverse Models** - Blend benefits from diversity
- [ ] ElasticNet - linear with L1+L2 regularization (different from LR)
- [ ] ExtraTrees - different splitting strategy than RF
- [ ] Re-try CatBoost in 5-model blend - might help with more models

**5. XGBoost Further Tuning**
- [ ] Try reg_alpha and reg_lambda (L1/L2 regularization)
- [ ] Try learning_rate=0.03 with n_estimators=3500

**6. Target Transformation**
- [ ] np.log1p(exam_score) - train models, np.expm1() predictions
- [ ] May help with extreme values

### TIER 3: Lower Priority (diminishing returns expected)

**Feature Engineering**
- [ ] Frequency encoding - encode by category frequency
- [ ] Combination/interaction encoding - combine categoricals, then target encode
- [ ] Numeric binning + encoding - bin numerics, then target encode
- [x] Target encoding (OOF) - already done, minimal improvement

**Other Ideas**
- [ ] Pseudo-labeling - use high-confidence test predictions
- [ ] LightGBM native categorical - LGB also supports it
- [ ] Test dropping LightGBM from blend - coefficient is negative but helps

### TIER 4: Skipped (Kaggle tricks or won't help)

- [ ] ~~Seed averaging~~ - Kaggle trick, not transferable to real projects
- [x] Feature interactions (study*attendance, etc.) - hurt LB
- [x] Explicit flags (low_effort, potential_ace) - XGBoost already finds these
- [x] Removing weak features - didn't help
- [x] KNN Regressor - works with 5 features, k=100, tiny improvement (coef=-0.024)
- [ ] ~~SVR~~ - too slow for 630K rows

---

### Completed Explorations

**Residual Analysis**
- [x] Check which categorical groups have highest errors - little variance (~6.8-7.0)
- [x] Check which numerical ranges have highest errors - high variance found
- [x] Understand where model is making mistakes - struggles with low-performing students
- **Conclusion: High-error cases are random noise, not a pattern.**

**Feature Engineering - Tried**
- [x] `study_hours * class_attendance` - hurt LB
- [x] `study_hours ** 2` - hurt LB
- [x] `study_hours * sleep_hours` - hurt LB
- [x] `sleep_hours * sleep_quality_encoded` - no improvement
- [x] `study_hours / sleep_hours` - no improvement
- [x] `low_effort` flag - didn't help (8.70401)
- [x] `potential_ace` flag - didn't help

**Prediction Clipping**
- [x] Test clipping to 0-100 - LB improved 8.78498 → 8.78445 (+0.00053)
- [x] Keep clipping in final pipeline

**XGBoost Tuning**
- [x] Lower learning_rate (0.1) with more n_estimators (1000) - improved LB to 8.70
- [x] Adjust max_depth (5) - helped
- [x] Current best: n_estimators=2500, max_depth=5, learning_rate=0.04

**Alternative Approaches**
- [x] **LightGBM** - similar CV to XGBoost (~8.75)
- [x] **Blend XGB + LightGBM** - 50/50 blend improved LB to 8.69561
- [x] **CatBoost** - CV 8.75, hurt blend (coef=0.095, LB 8.69579)
- [x] **TabM** - negative coefficient but improved blend
- [x] **Original dataset** - found, but synthetic train has identical distribution
- [x] Optimize blend weights - done via hill climbing
- [x] XGBoost native categorical - improved blend to 8.68830

---

## Key Learnings
1. Strong linear relationship with study_hours (0.76 correlation)
2. Default RF overfits badly (gap of 5.7)
3. XGBoost defaults have good regularization (gap of 0.13)
4. Simple Linear Regression is competitive on this dataset
5. fit_transform on train, transform on test (not fit_transform on both!)
6. Model struggles most with low-performing students (low study_hours, low sleep, low scores)
7. 960 predictions over 100, 322 predictions under 19 - clipping helps
8. LR predictions as feature must be OOF to avoid leakage (for XGB)
9. Target encoding must be done per-fold in CV, then full data for test
10. XGB native categorical (coef ~1.0) dominates the blend
11. **Leaky LR can work** - LGB with leaky LR gave best LB; fixing it made LB worse
12. **Negative blend coefficients are useful** - models with higher RMSE can act as error correctors
13. **Model diversity > individual accuracy** - different feature sets per model improves blend
14. **Don't over-engineer TabM** - adding features made it too similar to XGB, hurt blend
15. **CV-LB inversion = configuration issue** - feature inconsistency between models causes this
16. **Models need different configs** - XGB benefits from OOF + target encoding; LGB works best with leaky LR and no target encoding
17. **KNN needs few features** - curse of dimensionality is real; 5 features worked, 21 features got coef=0.000
18. **Manual formula > lr_preds** - hand-crafted formula with domain knowledge can outperform automated LR
