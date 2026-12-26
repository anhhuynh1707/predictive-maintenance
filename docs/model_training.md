# Spark model training

The assigned Kaggle v4 data supports classification of the same-row failure label. The training stage reads the 7,000 assigned train rows and 1,500 validation rows by their individual Parquet paths. It uses three fixed stratified training folds and leaves test scoring to the frozen evaluation workflow.

Each classifier uses the approved sensor fields. Imputation, categorical encoding, and optional scaling are fitted independently inside each cross-validation training subset. Candidates with identical preprocessing share its fitted stages within the same fold. Class weighting for logistic regression, random forest, and gradient-boosted trees uses inverse class frequencies from the fitting subset. Validation and out-of-fold scores retain their original class prevalence. The Spark MLP uses standardized features, two hidden layers of widths 12 and 6, and two output classes. Its input width comes from the fitted feature vector.

| Model family | Candidates |
| --- | --- |
| Majority comparator | Predict the majority class from the fitting subset |
| Logistic regression | Raw and engineered inputs, each with and without class weights |
| Random forest | Engineered inputs, 24 trees of maximum depth 5, with and without class weights |
| Gradient-boosted trees | Engineered inputs, 14 iterations of trees with maximum depth 4, with and without class weights |
| Multilayer perceptron | Standardized engineered inputs, fixed seed, up to 45 iterations |

Run training from the project root after building the snapshot splits.

```bash
python -m deployment.train --split-root artifacts/splits --artifacts artifacts --run-id assigned-v4
```

The command saves aggregated score Parquets `oof` and `validation`, a candidate registry, and a validation comparison at `artifacts/validation/assigned-v4/`. Each deployable version contains its Spark `PipelineModel` and input-schema manifest alongside it under `artifacts/models/`. The pipeline is reloaded and checked against 32 label-free validation records before the saved version generates validation predictions. Choose a fresh `--run-id` to preserve existing models and scored data.

The earliest verified model was `assigned-v4-baseline-logistic-raw`. It generated 1,500 validation predictions and the saved model exactly reproduced its 32 label-free probe scores. This preliminary run served as an end-to-end smoke test before the full three-fold comparison.
