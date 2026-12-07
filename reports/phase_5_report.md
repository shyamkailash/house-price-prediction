# Phase 5 – Model Improvement and Optimization

## 1. Overview
Phase 5 compared regularized linear and tree-based regression models, performed
hyperparameter optimization using training data only, and evaluated the selected
pipeline on the untouched holdout test set.

## 2. Dataset and split
- Dataset: Ames Housing featured dataset
- Target: `SalePrice`
- Training rows: 2,344
- Holdout test rows: 586
- Split: 80:20, `random_state=42`
- Raw predictor count: 85
- Encoded feature count: 321

## 3. Methodology and leakage prevention
The preprocessing pipeline was cloned and placed inside each model pipeline.
Cross-validation and hyperparameter search used only `X_train` and `y_train`.
Consequently, imputation, scaling, and categorical encoding were fitted within
each CV training fold. The holdout test set was not used for model selection.

## 4. Five-fold cross-validation
```
       Model  Folds     MAE_Mean     MAE_Std    RMSE_Mean    RMSE_Std  R2_Mean   R2_Std
  ExtraTrees      5 15257.792283 1430.022082 26169.673626 6794.274307 0.877217 0.064521
RandomForest      5 15925.475361 1464.427851 26450.156783 5752.603269 0.876656 0.054731
       Lasso      5 16291.895790 1313.716571 27984.592751 9102.461743 0.854983 0.101743
       Ridge      5 16608.699226 1103.281365 29328.840274 9141.715644 0.841377 0.107324
  ElasticNet      5 18584.670141 1091.766086 32193.556149 7626.038995 0.816595 0.091389
```

## 5. Hyperparameter optimization
Tuning used five-fold CV. ExtraTrees and RandomForest used six randomized
configurations each; Lasso used a five-value alpha grid. The search was run
serially to reduce memory pressure.

```
       Model      Search_Method  Best_CV_RMSE  Best_CV_RMSE_Std                                                                                                                                   Best_Params
  ExtraTrees RandomizedSearchCV  25530.812712       5084.610293 {"model__n_estimators": 100, "model__min_samples_split": 2, "model__min_samples_leaf": 4, "model__max_features": 0.8, "model__max_depth": 20}
RandomForest RandomizedSearchCV  25635.243588       5882.485821 {"model__n_estimators": 200, "model__min_samples_split": 2, "model__min_samples_leaf": 1, "model__max_features": 0.5, "model__max_depth": 20}
       Lasso       GridSearchCV  27514.426990       9660.288115                                                                                                                        {"model__alpha": 10.0}
```

## 6. Selected model
- Selected model: **ExtraTrees**
- Selection criterion: lowest best five-fold CV RMSE among tuned candidates
- Best parameters: `{"bootstrap": false, "ccp_alpha": 0.0, "criterion": "squared_error", "max_depth": 20, "max_features": 0.8, "max_leaf_nodes": null, "max_samples": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 4, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "monotonic_cst": null, "n_estimators": 100, "n_jobs": -1, "oob_score": false, "random_state": 42, "verbose": 0, "warm_start": false}`

## 7. Holdout test evaluation
| Metric | Phase 5 |
|---|---:|
| MAE | $15,613.13 |
| MSE | 741,019,753.5857 |
| RMSE | $27,221.68 |
| R² | 0.907575 |

## 8. Phase 4 baseline comparison
| Metric | Phase 4 | Phase 5 | Difference (Phase 5 - Phase 4) |
|---|---:|---:|---:|
| MAE | 15,652.7015 | 15,613.1298 | -39.5717 |
| RMSE | 28,630.3315 | 27,221.6780 | -1,408.6535 |
| R2 | 0.8978 | 0.9076 | +0.0098 |

## 9. Diagnostic visualizations
- `reports\figures\phase_5\actual_vs_predicted.png`
- `reports\figures\phase_5\residual_distribution.png`
- `reports\figures\phase_5\residuals_vs_predicted.png`
- `reports\figures\phase_5\cv_model_comparison.png`

## 10. Model persistence validation
- Complete preprocessing + estimator pipeline saved to `models/best_house_price_model.joblib`.
- Metadata saved to `models/best_house_price_model_metadata.json`.
- Reloaded pipeline prediction match: **True**.

## 11. Limitations
- Performance is measured on one holdout split and may vary across samples.
- Ames Housing is a historical dataset and does not represent current market prices.
- Model predictions are estimates, not professional property valuations.
- Tree ensembles may be less interpretable than linear models.
- No external or temporal validation was performed.

## 12. Conclusion
Phase 5 selected the model with the lowest tuned five-fold CV RMSE and evaluated
it once on the untouched test set. Reported metrics and plots are generated
from this execution.
