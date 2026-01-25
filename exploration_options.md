# Exploration Options

## Score Progression (Key Milestones)
| Model | CV RMSE | LB RMSE |
|-------|---------|---------|
| XGBoost (defaults) | 8.82 | 8.78 |
| XGBoost tuned | 8.74 | 8.70 |
| XGB + LGB RidgeCV blend | - | 8.695 |
| + XGB native + TabM | 8.665 | 8.616 |
| + KNN + manual linear formula | 8.658 | 8.613 |
| + model-specific feature removal | - | 8.612 |
| + study_hours_sin + study_hours_cos | 8.652 | 8.607 |
| + ExtraTrees | 8.651 | 8.606 |
| **+ clip to train min/max** | **8.651** | **8.606** |

**Current Best: LB 8.60579** | Target: 8.54 | Gap: ~0.066

---

## Current Best Configuration

### Models in Ensemble
| Model | Key Features | Role in Blend |
|-------|--------------|---------------|
| XGB (encoded) | linear_pred, target encoding, sin/cos | Minor contributor |
| XGB (native) | linear_pred, native categoricals (no exam_difficulty) | **Dominant** |
| LGB | Leaky LR, no target encoding | Error corrector |
| TabM | Simple 21 features | Diversity |
| KNN | 4 features (no sleep_hours, no age), k=125, uniform weights | Minor corrector |
| ExtraTrees | All features incl linear_pred | Diversity (bagging vs boosting) |

### Key Features
- `linear_pred`: Manual formula with LUT values (93% importance in XGB)
- `study_hours_sin`: `sin(2π * study_hours / 12)` - 0.07 residual correlation
- `study_hours_cos`: `cos(2π * study_hours / 12)` - 0.08 residual correlation

### Blending
- Two-level RidgeCV stacking
- Negative coefficients for LGB/TabM (error correctors)

---

## Still To Explore

**Low Priority:**

**Low Priority:**
- [ ] XGBoost reg_alpha/reg_lambda tuning
- [ ] Median blending

---

## What Worked

1. **Manual linear formula (linear_pred)** - captures 93% of signal
2. **Ensemble diversity** - different configs per model > tuning all the same
3. **Negative blend coefficients** - higher RMSE models can be error correctors
4. **Model-specific feature removal** - exam_difficulty from XGB native, sleep_hours from KNN
5. **Sin/cos transforms** - different split mechanics, not capturing non-linearity
6. **Leaky LR for LGB** - intentional "leak" works better than proper OOF
7. **Residual correlation for feature selection** - predicts which features will help
8. **ExtraTrees for diversity** - bagging vs boosting provides different predictions; 0.996 correlation but still helped LB
9. **Clip to training set bounds** - clipping predictions to train min/max improved LB (8.60595 → 8.60579); synthetic test data has similar bounds

## What Didn't Work

1. **Systematic feature engineering** - interactions, polynomials, categorical pairs all hurt (linear_pred dominates)
2. **Tuning LGB to match XGB** - reduced diversity, hurt LB
3. **Optimizing LUT values** - component optimization ≠ system optimization
4. **Frequency encoding** - all CVs worse
5. **Binning numerical features** - relationships are linear
6. **Forum origin target encoding** - didn't match their results
7. **Pseudo-labeling** - 630K rows is enough, confident predictions don't add info
8. **Multi-level XGB stacking** - RidgeCV already optimal
9. **Adding original 20K dataset** - CV worse (8.6575 → 8.6869); test is synthetic, original patterns don't match
10. **LightGBM native categorical** - tiny CV improvement (8.7045 → 8.6987), no LB improvement
11. **Simplifying to 2 models** - ElasticNet zeroed 5/7 models, but LB worse; "redundant" models are error correctors
12. **Different sin/cos periods** - all periods (6,8,10,12,14,16,24) have ~0 residual correlation; period=12 already captured the signal
13. **Target transformation (log1p)** - skewness near zero (-0.048); inverted-U heteroscedasticity (middle has higher variance) not fixable with standard transforms
14. **Middle-range student analysis** - no systematic residual patterns; remaining error is irreducible noise
15. **ExtraTrees without linear_pred** - hoped to create diversity, but raw features contain same info; LB worse (8.60670 vs 8.60595)
16. **Blind submission blending** - averaged 7 best submissions; LB 8.60661 (worse than 8.60595); submissions too similar to benefit from averaging
17. **Rounding predictions to 1 decimal** - LB 8.60588 vs 8.60586; slightly worse, reverted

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
27. **Residual correlation predicts feature value** - study_hours_sin had 0.07 residual corr (helped), class_attendance_sin had 0.00 (didn't help); check residuals before adding features
28. **Sine helps through split mechanics, not non-linearity** - even with linear relationships, sine lets XGBoost select middle ranges in one split
29. **Original data hurts when test is synthetic** - Playground Series generates synthetic test data; original has different patterns that confuse the model
30. **High correlation ≠ redundant** - OOF predictions 0.99+ correlated, ElasticNet zeros 5/7 models, but LB worse without them; they fix edge cases
31. **ElasticNet for model selection** - L1 regularization identifies truly contributing models; useful diagnostic even if you keep all models
32. **Middle-range variance is irreducible** - Analyzed students with predictions 40-70 (highest error variance); residual means ~0 across all feature values; no systematic bias to fix; "average" students are inherently harder to predict
33. **Bagging adds diversity even with high correlation** - ExtraTrees (0.996 corr, 8.84 RMSE) still improved LB when added to boosting ensemble; different algorithm families = different error patterns
34. **Removing derived features doesn't remove information** - Dropping linear_pred from ExtraTrees didn't reduce correlation much (0.9957→0.9935) because raw features contain the same information; model just reconstructs it less efficiently
35. **Blind submission blending needs diverse submissions** - Averaging 7 submissions didn't help (8.60661 vs 8.60595); all submissions dominated by same linear_pred signal = highly correlated = no benefit from averaging
36. **Clip predictions to training bounds** - Synthetic test data likely has similar min/max as training; clipping out-of-range predictions reduces RMSE penalty
37. **KNN: fewer features + uniform weights** - Removed age, changed to uniform weights, k=125; CV improved 8.9114→8.8594; simpler model may generalize better to private LB
38. **Keep full precision in predictions** - Rounding to 1 decimal hurt LB slightly; RMSE benefits from extra decimal precision even if targets appear rounded

---

## Completed Explorations (Details)

### Sine/Cosine Transforms ✓
- study_hours_sin: -0.5 corr with target, 0.07 with residuals → **helped**
- study_hours_cos: -0.7 corr with target, 0.08 with residuals → **helped**
- class_attendance_sin: 0.00 residual correlation → removed, no effect
- Both relationships are LINEAR, yet transforms helped (different split mechanics)

### LUT Optimization ✓
- Formula RMSE improved 9.04 → 8.93 in isolation
- But XGB CV got worse, LB got worse
- Reverted - XGBoost calibrated to "suboptimal" formula

### LightGBM Tuning ✓
- Matching XGB params improved individual CV by 0.07
- But LB got worse (8.613 → 8.614)
- Coefficients shifted: LGB became too similar to XGB native
- Reverted to defaults for diversity

### Systematic Feature Engineering ✓
- Numerical interactions (18 features): hurt CV
- Categorical pair target encoding (21 pairs): hurt CV
- Polynomial features: neutral
- linear_pred dominates, blocking other features

### Pseudo-labeling ✓
- Used KNN neighbor variance and ensemble variance as confidence measures
- 27K high-confidence rows = only 4% more data
- Confident predictions are "easy" cases - don't add information
- Skipped

### Multi-level Stacking ✓
- XGB meta-learner: worse than RidgeCV
- Two-level RidgeCV: tiny improvement (0.0003), neutral on LB
- Keeping two-level since not hurting

### Original 20K Dataset ✓
- Added original Exam_Score_Prediction.csv (20K rows) to training
- CV got worse: 8.6575 → 8.6869
- Reason: Test set is synthetic, follows synthetic patterns not original patterns
- Reverted

### LightGBM Native Categorical ✓
- Used `categorical_feature` parameter instead of label encoding
- CV improved slightly: 8.7045 → 8.6987
- LB unchanged (8.60678 vs 8.60669)
- Kept lgb_native but no significant gain

### Model Simplification Analysis ✓
- OOF correlation matrix: all models 0.987-0.999 correlated
- ElasticNet zeroed 5/7 models: only xgb (0.103) + xgb_native (0.898) kept
- But 2-model blend: CV 8.6550 (better), LB 8.612 (worse)
- Negative-coefficient models act as error correctors on edge cases
- Kept full 7-model ensemble

### Different Sin/Cos Periods ✓
- Tested periods: 6, 8, 10, 12, 14, 16, 24
- All residual correlations essentially zero (0.0001-0.0002)
- Period=12 already captured the periodic signal
- No benefit to trying other periods

### Target Transformation ✓
- Skewness: -0.048 (nearly symmetric, no skew to correct)
- Heteroscedasticity pattern: inverted U-shape
  - Low preds (16-25): std ~3.9
  - Middle preds (42-68): std ~5.3-5.4 (highest)
  - High preds (95-104): std ~3.5
- Log1p designed for funnel shape, won't help inverted-U
- Pattern reflects genuine uncertainty: extreme students are predictable, middle students have more variability
- Skipped

### Middle-Range Student Analysis ✓
- Analyzed students with predictions 40-70 (highest error variance)
- Checked residual patterns by: study_hours, class_attendance, sleep_hours, age
- Result: Residual means ~0 across ALL feature values
- No systematic over/under-prediction for any feature value
- Std consistent (~8.5-9.0) across all values
- Conclusion: Remaining error is random noise, not missing signal
- Middle-range students are inherently harder to predict (factors not in data)

### ExtraTrees ✓
- Added ExtraTrees with all features including linear_pred
- Individual RMSE: 8.8402 (higher than XGB)
- Correlation with xgb_native: 0.9957 (still high)
- Added to blend: CV 8.6511, **LB 8.60595 (new best!)**
- Tried without linear_pred: RMSE 8.8999, correlation 0.9935, LB 8.60670 (worse)
- Conclusion: Keep linear_pred in ExtraTrees; removing it doesn't add meaningful diversity since raw features contain the same information

### Blind Submission Blending ✓
- Averaged 7 best submission files (submissions 62-68)
- LB: 8.60661 (worse than best 8.60595)
- All submissions highly correlated due to linear_pred dominance
- Averaging correlated predictions just averages noise, doesn't reduce error

### KNN Tuning ✓
- Removed age feature (now 4 features: study_hours, class_attendance, linear_pred, study_hours_sin)
- Changed weights from 'distance' to 'uniform'
- Changed n_neighbors from 100 to 125
- CV improved: 8.9114 → 8.8594
- Blend CV improved: 8.6509
- LB slightly worse: 8.60586 vs 8.60579
- Decision: Keep improved KNN; trusting CV for private LB generalization
