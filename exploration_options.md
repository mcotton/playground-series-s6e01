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
| + manual linear formula as feature | - | 8.61303 |
| + remove exam_difficulty from XGB native | - | 8.61240 |
| + tweak KNN, remove sleep_hours from KNN | - | 8.61235 |
| **+ sine transforms (study_hours, class_attendance)** | - | **8.60878** |

---

## Current Best Configuration (LB: 8.60878)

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

### TIER 0: Simple Steps We Skipped (do these first!)

**1. Basic EDA Checks**
- [x] Compare train vs test distributions - very similar, no domain shift to exploit
- [ ] Look at prediction distribution vs actual distribution
- [ ] Check for outliers or weird values

**2. Simple Blending Comparison**
- [x] Simple average vs RidgeCV - RidgeCV wins (8.6708 vs 8.7297), negative coefficients do real work
- [ ] Median vs mean blending
- [ ] Try different blend weights manually

**3. LightGBM Tuning** - Tested, keeping defaults is better for diversity
- [x] Match XGB params: n_estimators=2500, learning_rate=0.04, max_depth=5 - **hurt LB** (see below)
- [x] ~~Add target encoding to LGB~~ - tried, made score worse
- [x] Keep leaky LR - confirmed, this works best for LGB

**4. Simple Feature Engineering**
- [x] Frequency encoding - tried on all models, all CVs got worse, skipped
- [x] Bin numerical features - checked with qcut/boxplots, relationships are linear or flat, no natural breakpoints
- [ ] Check groupby means for ALL features (like we did for manual formula)

**5. Post-processing**
- [x] Round predictions - exam_score has 1 decimal precision, rounding to 1 decimal is neutral (8.6708 vs 8.6709)
- [ ] Check if prediction bounds match actual bounds
- [x] Analyze residuals of final predictions - no categorical bias (all groups ±0.01), study_hours bins have similar error (6.7-7.1), remaining error appears to be irreducible noise

### TIER 1: Medium Complexity (after simple steps)

**6. Multi-level Stacking** - Learn meta-learning techniques
- [x] Tried XGB as meta-learner instead of RidgeCV
- [x] XGB meta CV: 8.6633, RidgeCV CV: 8.6583 - **RidgeCV wins**
- [x] Two-level stacking: RidgeCV output fed into second RidgeCV
- [x] Level 1 RMSE: 8.6578, Level 2 RMSE: 8.6575 (tiny improvement)
- [x] LB: 8.61235 (same as before) - keeping it since not hurting
- **Conclusion:** Linear blend is already optimal. Two-level adds complexity but neutral on LB.

**7. Try 10-fold CV** - More stable estimates
- [x] Skipped - CV-LB correlation already good; with 630K rows, 5-fold is sufficient
- 10-fold mainly helps with noisy CV or small datasets (neither applies here)

**8. More Diverse Models**
- [ ] ElasticNet - linear with L1+L2 regularization
- [ ] ExtraTrees - different splitting strategy than RF
- [ ] Re-try CatBoost in 5-model blend

### TIER 2: Lower Priority

**9. XGBoost Further Tuning**
- [ ] Try reg_alpha and reg_lambda (L1/L2 regularization)
- [ ] Try learning_rate=0.03 with n_estimators=3500

**10. Target Transformation**
- [ ] np.log1p(exam_score) - train models, np.expm1() predictions

**Other Ideas**
- [x] Pseudo-labeling - explored but skipped (see below)
- [ ] LightGBM native categorical
- [x] Tune LUT values in linear_formula - **tried, hurt LB** (see below)

**Non-linear Transforms to Try (based on sine success)**
- [ ] Cosine transforms: `cos(2π * study_hours / 12)`, `cos(2π * class_attendance / 12)`
- [ ] Sine/cosine of sleep_hours: `sin(2π * sleep_hours / 12)`
- [ ] Different periods: try period 6, 24 instead of 12
- [ ] Other transforms: log1p, sqrt, squared

**Pseudo-labeling Analysis**
- Used KNN to find neighbor variance as confidence measure
- Distribution: 10th pct = 5.50 variance (27K rows), 25th pct = 6.69 (67K rows)
- Pseudo-label stats matched training well (mean 64.95 vs 62.51)
- Also checked ensemble variance (model disagreement): mean 1.23, 10th pct 0.22
- Low ensemble variance = models agree = good blend, but also = pseudo-labels won't add new info
- **Skipped because:** Adding 27K "easy" rows to 630K training = only 4% more data of the least informative type
- Pseudo-labeling helps with limited data or diverse cases; we have neither

### Systematic Feature Engineering - TESTED, DIDN'T HELP
**Reference:** Single XGBoost with 100+ features achieves 8.54 (vs our 8.61 with ensemble)

**Results:**
| Approach | CV Result | vs Baseline |
|----------|-----------|-------------|
| Baseline (linear_pred only) | **8.6657** | - |
| + Numerical interactions (18 features) | 8.7232 | worse |
| + Categorical pair target encoding (21 pairs) | 8.6797 | worse |
| - linear_pred + all features | 8.7417 | much worse |
| + linear_pred polynomials only | 8.6659 | neutral |
| Full blender with polynomials + clustering | LB 8.63883 | worse than 8.61303 |

**Conclusion:** linear_pred is so dominant (93% importance) that adding features just adds noise. XGBoost already has what it needs from the formula.

**The 8.54 gap remains unexplained.** The top solution must be doing something fundamentally different:
- Maybe a better formula than our linear_pred
- Maybe a completely different feature engineering approach
- Maybe using the original dataset differently
- Maybe hyperparameter tuning we haven't tried

**Not worth pursuing further:**
- [x] Numerical interactions - hurt CV
- [x] Categorical pair target encoding - hurt CV
- [x] Polynomial features of linear_pred - neutral
- [x] Feature clustering - hurt LB

### TIER 3: Skipped (Kaggle tricks or won't help)

- [ ] ~~Seed averaging~~ - Kaggle trick, not transferable to real projects
- [x] Feature interactions (study*attendance, etc.) - hurt LB
- [x] Explicit flags (low_effort, potential_ace) - XGBoost already finds these
- [x] Removing weak features - didn't help
- [x] KNN Regressor - works with 5 features, k=100, tiny improvement (coef=-0.024)
- [ ] ~~SVR~~ - too slow for 630K rows

---

### Completed Explorations

**Residual Prediction (predict residual instead of target)**
- [x] XGBoost predicting residuals - didn't help (LB 8.61415 vs 8.61303)
- [x] LightGBM predicting residuals - worse CV, didn't submit
- **Conclusion:** XGBoost is flexible enough to learn the same thing either way. No benefit from explicit residual prediction.

**LightGBM Tuning**
- [x] Matched XGB params: n_estimators=2500, max_depth=5, learning_rate=0.04, subsample=0.8, max_bin=2048
- [x] Individual CV improved significantly: 8.7504 → 8.6783 (-0.072)
- [x] But LB got worse: 8.61303 → 8.61390
- [x] Coefficients shifted: LGB flipped from -0.122 to +0.282, XGB native dropped from 1.118 to 0.793
- **Conclusion:** Tuned LGB became too similar to XGB native, losing diversity. Rolled back to defaults.

**Forum Origin Target Encoding Approach**
- [x] Tried removing linear_pred and adding binned numerical origin target encoding (orig_te_study_hours, etc.)
- [x] CV got worse: 8.6868 vs 8.6657 with linear_pred
- [x] Feature importances didn't match forum graph - orig_te_study_hours had 0% importance (should be 28%)
- **Conclusion:** linear_pred is more effective than forum's approach. Reverted.

**LUT Value Optimization**
- [x] Used scipy.optimize.minimize (Nelder-Mead) to tune 11 formula parameters
- [x] Formula RMSE improved: 9.0381 → 8.9275 (better in isolation)
- [x] But XGB CV got worse: 8.8575 → 8.8589, XGB native: 8.6651 → 8.6656
- [x] LB got worse: 8.61235 → 8.61632
- **Conclusion:** Component optimization ≠ system optimization. XGBoost was calibrated to work with the "suboptimal" formula; its imperfections give XGBoost something to correct. Reverted.

**Sine Transform Features (from forums)**
- [x] Added: `sin(2π * study_hours / 12)` and `sin(2π * class_attendance / 12)`
- [x] study_hours_sin has -0.5 correlation with exam_score (vs 0.76 for raw study_hours)
- [x] Creates non-linear view: peaks at ~3 hours, negative at ~8 hours
- [x] **LB improved: 8.61235 → 8.60878**
- **Key insight:** Non-linear transforms add diversity even when derived from same variable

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
19. **Start simple** - `groupby().mean()` often reveals everything; don't jump to complex models before basic EDA
20. **Don't tune all models the same** - LGB with XGB params improved individual CV but hurt LB; similar configs = correlated predictions = less ensemble diversity
21. **A dominant feature blocks other features** - linear_pred has 93% importance; adding more features just adds noise because XGBoost already has what it needs
22. **More features ≠ better** - systematic feature engineering (interactions, polynomials, categorical pairs) all hurt CV when a strong formula feature exists
23. **Model-specific feature removal helps diversity** - removing exam_difficulty from XGB native and sleep_hours from KNN improved LB; removing same features from all models hurt (reduces diversity)
24. **Pseudo-labeling needs limited data or diverse cases** - with 630K rows, adding confident (easy) predictions just confirms what model already knows; not worth the complexity
25. **Component optimization ≠ system optimization** - optimizing linear_pred formula in isolation hurt XGBoost CV and LB; the "suboptimal" formula gives XGBoost room to correct
26. **Non-linear transforms add diversity** - sine transform of study_hours (-0.5 corr) adds different view than raw study_hours (0.76 corr); same data, different perspective helps
