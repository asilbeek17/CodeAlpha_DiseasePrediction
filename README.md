# Disease Prediction from Medical Data

Estimates the probability of heart disease, diabetes and breast cancer from patient data.
Built for Task 4 of the CodeAlpha machine learning internship.

- logistic regression, SVM, random forest and XGBoost, compared with nested cross-validation
- decision thresholds chosen for screening, where missing a sick patient is the worse mistake
- the heart model tested on three hospitals it has never seen
- a web page and a command line tool that also show what influenced a prediction

> This is a student project for learning. It is not a medical device and must not be used to judge anyone's health.

![Web demo](reports/demo.png)

## Quick start

Python 3.10 or newer. Data and models are included.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                    # then open http://127.0.0.1:8000
```

If your library versions differ from the ones the models were saved with, the models are refitted
at the first start. That takes a few seconds.

From the command line:

```bash
python predict.py heart age=63 sex=1 cp=4 trestbps=145 thalach=120
python predict.py diabetes --csv samples/diabetes_patients.csv
python predict.py heart --features        # names and codes of all features
```

## Results

Mean over 4 x 5 folds of nested cross-validation (`python evaluate.py`, all numbers in `reports/metrics.json`).

![AUC of all models](reports/overview.png)

| AUC | Baseline | Logistic regression | SVM | Random forest | XGBoost |
|---|---|---|---|---|---|
| Heart disease (303 patients) | 0.707 | **0.913** | 0.912 | 0.906 | 0.903 |
| Diabetes (768 patients) | 0.790 | 0.836 | 0.836 | 0.838 | **0.840** |
| Breast cancer (569 patients) | 0.938 | **0.995** | 0.995 | 0.991 | 0.993 |

The baseline is a logistic regression on almost nothing: age and sex, glucose, or mean radius.

**The four models are practically tied.** The differences are much smaller than the standard error. The rule
used here was fixed before looking at the results: take the simplest model within one standard error of the
best one. That is logistic regression three times. With a few hundred patients there is little for a more
complex model to find.

### Accuracy hides the important mistakes

| Logistic regression | Accuracy | Sick patients found | Healthy patients cleared |
|---|---|---|---|
| Heart, cut-off 50 % | 85.1 % | 78.7 % | 90.6 % |
| Heart, screening threshold | 79.8 % | 88.9 % | 72.1 % |
| Diabetes, cut-off 50 % | 76.7 % | 55.1 % | 88.3 % |
| Diabetes, screening threshold | 68.4 % | 89.6 % | 57.0 % |
| Breast cancer, cut-off 50 % | 97.5 % | 94.8 % | 99.0 % |
| Breast cancer, screening threshold | 96.8 % | 96.3 % | 97.1 % |

With the usual 50 % cut-off the diabetes model misses almost half of the sick patients. The screening
threshold aims to find 90 % of them (97 % for breast cancer) and is chosen on training data only. The price is
more false alarms, and a lower accuracy.

### Does the heart model work in another hospital?

Trained on Cleveland, tested on the three other hospitals of the UCI collection (logistic regression, 95 % interval):

| | Patients | Sick | AUC, all 13 features | AUC, 10 basic features |
|---|---|---|---|---|
| Cleveland (cross-validation) | 303 | 46 % | 0.91 | - |
| Budapest | 294 | 36 % | 0.90 (0.86 - 0.93) | 0.88 (0.84 - 0.92) |
| Zurich/Basel | 123 | 93 % | 0.75 (0.54 - 0.92) | 0.76 (0.60 - 0.90) |
| Long Beach | 200 | 74 % | 0.71 (0.63 - 0.79) | 0.74 (0.66 - 0.82) |

It transfers well to Budapest and much worse to the others. The reasons are visible in the data: far more
patients there are sick, and the thallium scan and fluoroscopy, two of the most useful features, were hardly
ever recorded. The probabilities are off as well: in Long Beach the full model expects 44 % sick patients on average
and the real number is 74 %. A good score on one hospital says little about the next one. The Swiss interval is
wide because only 8 patients there are healthy.

### Details per disease

ROC curves, calibration and feature importance:
[heart](reports/heart.png) · [diabetes](reports/diabetes.png) · [breast cancer](reports/breast.png)

![Heart disease](reports/heart.png)

## Traps in the data

- **Zeros that mean "not measured".** In the diabetes data 374 of 768 insulin values are 0, and there are zeros for
  glucose, blood pressure, skin fold and BMI too. All Swiss cholesterol values are 0. They are treated as missing.
- **Reversed labels.** scikit-learn codes malignant as 0 and benign as 1. Used as it is, "sensitivity" would describe
  the healthy group. Here 1 is always the disease.
- **Leakage.** Filling gaps and scaling before splitting lets information from the test patients into the training.
  Both steps are part of the pipeline and are learned from the training folds only.
- **"No chest pain" raises the risk.** This looks like a bug, but everyone in the heart data was already sent for an
  angiography. Patients without pain were there for another serious reason. The model describes referred
  patients, not the general population.

## How the evaluation works

The datasets are small. With one 80/20 split, the ranking of the models changes with the random seed. So:

1. An outer loop splits the patients into 5 parts, 4 times. Every score comes from patients the model did not see.
2. An inner 5-fold loop on the training part selects the hyperparameters and the screening threshold.
3. The standard error uses the correction by Nadeau and Bengio, because the folds share training data.

The final models are then fitted on all patients. The explanations in the demo replace one value at a time by the typical value
of the dataset and show how the probability changes. They describe the model, not medical causes.

## Running everything again

```bash
python evaluate.py        # compares the models, about 10 min on 2 cores
python train.py           # fits the final models, a few seconds
python -m pytest          # tests
```

## Project layout

```
app.py              web demo
predict.py          command line predictions
evaluate.py         model comparison, writes reports/
train.py            fits and saves the final models
medpredict/
  datasets.py       loading, cleaning, description of every feature
  models.py         pipelines and hyperparameter grids
  evaluation.py     nested cross-validation, choice of the model
  metrics.py        sensitivity, thresholds, confidence intervals
  predictor.py      saving, loading, input checks, explanations
  plots.py          figures
data/  models/  reports/  samples/  tests/
```

## Limitations

- The data is old (the heart data is from 1988) and comes from narrow groups. The diabetes data only contains women of Pima
  heritage aged 21 or older, so the model says nothing about men or other populations.
- Correlations between features make the importance values unreliable for breast cancer. Radius, perimeter and area measure
  nearly the same thing, so the model hardly misses one of them.
- The models find patterns, not causes.

## Ideas for later

- recalibrate the heart model with a few patients from a new hospital and measure how much that helps
- compare the errors for women and men in the heart data
- try a larger and newer dataset, for example NHANES

## Data

- Heart disease: Janosi, Steinbrunn, Pfisterer, Detrano, UCI Machine Learning Repository, doi:10.24432/C52P4X (CC BY 4.0).
  Data collected at the Hungarian Institute of Cardiology, Budapest (A. Janosi), University Hospital Zurich (W. Steinbrunn),
  University Hospital Basel (M. Pfisterer), and V.A. Medical Center Long Beach and Cleveland Clinic Foundation (R. Detrano).
- Diabetes: Pima Indians Diabetes Database, National Institute of Diabetes and Digestive and Kidney Diseases.
- Breast cancer: Wisconsin Diagnostic Breast Cancer, UCI Machine Learning Repository, loaded from scikit-learn.
