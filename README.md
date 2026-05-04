# IEEE-CIS Fraud Detection

## პროექტის სათაური

IEEE-CIS Fraud Detection — თაღლითური ტრანზაქციების პროგნოზირება მანქანური სწავლების pipeline-ებით.

---

## Kaggle-ის კონკურსის მოკლე მიმოხილვა

პროექტი ეფუძნება Kaggle-ის **IEEE-CIS Fraud Detection** კონკურსს. ამოცანა არის ბინარული კლასიფიკაცია: თითოეული ტრანზაქციისთვის უნდა განისაზღვროს ალბათობა, არის თუ არა ტრანზაქცია თაღლითური. სამიზნე ცვლადია `isFraud`, ხოლო ძირითადი შეფასების მეტრიკაა **ROC AUC**.

მონაცემები შედგება ორი ძირითადი ნაწილისგან:

- transaction მონაცემები (`train_transaction.csv`, `test_transaction.csv`)
- identity მონაცემები (`train_identity.csv`, `test_identity.csv`)

ეს ცხრილები გაერთიანდა `TransactionID` სვეტის მიხედვით.

---

## ჩემი მიდგომა პრობლემის გადასაჭრელად

პროექტში გამოყენებულია ცალკე notebook თითოეული მოდელის არქიტექტურისთვის. თითოეულ notebook-ში ცალკე გამოყოფილია შემდეგი ეტაპები:

- Cleaning
- Feature Engineering
- Feature Selection
- Training
- MLflow Tracking
- Final Pipeline Saving

ყველა არქიტექტურისთვის შეიქმნა ცალკე MLflow experiment. თითო experiment-ის შიგნით run-ები ასახავს preprocessing-ის, feature engineering-ის, feature selection-ისა და training-ის განსხვავებულ ვერსიებს.

---

## რეპოზიტორიის სტრუქტურა

```text
ieee-cis-fraud-detection-mlops/
│
├── data/
│   └── raw/
│       ├── train_transaction.csv
│       ├── train_identity.csv
│       ├── test_transaction.csv
│       ├── test_identity.csv
│       └── sample_submission.csv
│
├── artifacts/
│   ├── LogisticRegression/
│   ├── RandomForest/
│   ├── XGBoost/
│   ├── LightGBM/
│   └── final/
│
├── submissions/
│   └── submission_champion.csv
│
├── src/
│   ├── config.py
│   ├── fraud_pipeline.py
│   └── __init__.py
│
├── model_experiment_LogisticRegression.ipynb
├── model_experiment_RandomForest.ipynb
├── model_experiment_XGBoost.ipynb
├── model_experiment_LightGBM.ipynb
├── model_register_champion.ipynb
├── model_inference.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ყველა ფაილის განმარტება

### `src/fraud_pipeline.py`
მოიცავს საერთო preprocessing, feature engineering, feature selection, model building და MLflow logging ფუნქციებს. ეს ფაილი გამოიყენება ყველა მოდელის notebook-ში, რათა preprocessing ლოგიკა ერთნაირი და გამეორებადი იყოს.

### `src/config.py`
მოიცავს MLflow/DagsHub კონფიგურაციას environment variable-ებიდან. გამოყენებულია იმისთვის, რომ notebook-ებში hardcoded token არ იყოს.

### `model_experiment_LogisticRegression.ipynb`
Logistic Regression არქიტექტურის ექსპერიმენტები. გამოყენებულია scale-sensitive preprocessing, One-Hot Encoding და SelectKBest feature selection.

### `model_experiment_RandomForest.ipynb`
RandomForest არქიტექტურის ექსპერიმენტები. გამოყენებულია ordinal encoding, tree-based feature selection და სხვადასხვა სიღრმის/regularization-ის მქონე მოდელები.

### `model_experiment_XGBoost.ipynb`
XGBoost არქიტექტურის ექსპერიმენტები. აქ ტესტირდება baseline, basic feature engineering, extended feature engineering, tree-based selection და overfit candidate.

### `model_experiment_LightGBM.ipynb`
LightGBM არქიტექტურის ექსპერიმენტები. გამოიყენება boosting pipeline-ები სხვადასხვა feature engineering და hyperparameter კონფიგურაციებით.

### `model_register_champion.ipynb`
ყველა არქიტექტურის final pipeline run-ებიდან არჩევს საუკეთესო validation ROC AUC-ის მქონე მოდელს და არეგისტრირებს MLflow Model Registry-ში.

### `model_inference.ipynb`
Model Registry-დან ტვირთავს `champion` alias-ის მქონე მოდელს და აგენერირებს Kaggle submission ფაილს.

---

## Feature Engineering

გატესტილია სამი ძირითადი feature engineering დონე:

### 1. `feature_set = none`
გამოიყენება მხოლოდ საწყისი ცვლადები preprocessing-ის შემდეგ. ეს მიდგომა baseline-ად გამოიყენება.

### 2. `feature_set = basic`
ემატება დროისა და ტრანზაქციის თანხასთან დაკავშირებული features:

- `Transaction_hour`
- `Transaction_day`
- `TransactionAmt_log`
- `TransactionAmt_decimal`
- `TransactionAmt_to_card1_mean`
- `TransactionAmt_to_ProductCD_mean`
- `has_addr1`
- `has_dist1`

### 3. `feature_set = extended`
basic features-ს ემატება identity/card/email კომბინაციები:

- `card1_card2`
- `P_email_prefix`
- `R_email_prefix`
- `same_email_domain`

---

## კატეგორიული ცვლადების რიცხვითში გადაყვანა

გატესტილია ორი encoding მიდგომა:

### One-Hot Encoding
გამოყენებულია LogisticRegression-ისთვის. მაღალი cardinality-ის გამო One-Hot Encoding შეზღუდულია უსაფრთხო კატეგორიულ ცვლადებზე.

### Ordinal Encoding
გამოყენებულია RandomForest, XGBoost და LightGBM მოდელებისთვის. ეს მიდგომა memory-efficient არის და უკეთ ერგება tree-based მოდელებს.

---

## Nan მნიშვნელობების დამუშავება

გამოტოვებული მნიშვნელობების დამუშავება ხდება preprocessing pipeline-ის შიგნით:

- რიცხვითი სვეტები: `median` imputation
- კატეგორიული სვეტები: `most_frequent` imputation

ამ მიდგომით train და test მონაცემებზე preprocessing ერთნაირად სრულდება და leakage-ის რისკი მცირდება.

---

## Cleaning მიდგომები

Cleaning ეტაპზე გატესტილია:

- memory reduction numeric downcasting-ით
- identity და transaction ცხრილების merge
- missing value imputation
- scale-sensitive მოდელებისთვის `StandardScaler`
- tree-based მოდელებისთვის scaler-ის გარეშე pipeline

Linear მოდელებზე scaling აუცილებელია, ხოლო tree-based მოდელებისთვის scaling საჭირო არ არის.

---

## Feature Selection

გატესტილი feature selection მიდგომებია:

### Selector-ის გარეშე
baseline ვარიანტი ყველა არქიტექტურისთვის.

### SelectKBest
გამოყენებულია LogisticRegression მოდელთან, `mutual_info_classif` ფუნქციით.

### Tree-based SelectFromModel
გამოყენებულია RandomForest, XGBoost და LightGBM მოდელებთან. selector აგებულია ExtraTreesClassifier-ის feature importance-ზე.

---

## Training

## ტესტირებული მოდელები

პროექტში გათვალისწინებულია შემდეგი არქიტექტურები:

- LogisticRegression
- RandomForestClassifier
- XGBClassifier
- LGBMClassifier

თითოეული არქიტექტურისთვის ცალკე notebook და ცალკე MLflow experiment არის შექმნილი.

---

## Hyperparameter ოპტიმიზაციის მიდგომა

ჰიპერპარამეტრები შეირჩა რამდენიმე განსხვავებული სცენარის შესამოწმებლად:

- მარტივი baseline მოდელი
- feature engineering-ით გაუმჯობესებული მოდელი
- feature selection-ით შემცირებული feature space
- tuned მოდელი
- overfit candidate მოდელი

ამ მიდგომით შესაძლებელი ხდება როგორც საუკეთესო მოდელის შერჩევა, ისე underfitting და overfitting შემთხვევების ანალიზი.

---

## MLflow Tracking

MLflow-ზე ექსპერიმენტები სტრუქტურირებულია მოდელის არქიტექტურის მიხედვით:

- `LogisticRegression_Training`
- `RandomForest_Training`
- `XGBoost_Training`
- `LightGBM_Training`

თითოეულ experiment-ში დალოგილია შესაბამისი run-ები:

- Cleaning baseline
- Feature engineering run
- Feature selection run
- Training / tuned run
- Final pipeline run

### ჩაწერილი პარამეტრები

- model architecture
- feature set
- encoding type
- imputation strategy
- selector type
- model hyperparameters

### ჩაწერილი მეტრიკები

- `cv_train_auc_mean`
- `cv_valid_auc_mean`
- `cv_valid_auc_std`
- `overfit_gap`

### ჩაწერილი არტიფაქტები

- leaderboard csv ფაილები
- best pipeline summary json ფაილები
- final model artifacts

---

## საუკეთესო მოდელის შერჩევა

ყველა არქიტექტურის საუკეთესო pipeline ინახება MLflow artifact-ად. შემდეგ `model_register_champion.ipynb` არჩევს ყველაზე მაღალი `cv_valid_auc_mean` მქონე pipeline-ს და არეგისტრირებს მას Model Registry-ში სახელით:

- `ieee-cis-fraud-champion`

საუკეთესო version-ს ენიჭება alias:

- `champion`

---

## Inference

`model_inference.ipynb` ტვირთავს საუკეთესო მოდელს MLflow Model Registry-დან:

```python
models:/ieee-cis-fraud-champion@champion
```

შემდეგ raw test მონაცემებზე უშვებს სრულ pipeline-ს და ქმნის submission ფაილს:

- `submissions/submission_champion.csv`

---

## საუკეთესო მოდელის შედეგები

ექსპერიმენტების გაშვების შემდეგ ამ ნაწილში შეივსება საბოლოო შედარებითი ცხრილი:

| model_architecture | best_run_name | cv_train_auc_mean | cv_valid_auc_mean | overfit_gap |
|---|---|---:|---:|---:|
| LogisticRegression |  |  |  |  |
| RandomForest |  |  |  |  |
| XGBoost |  |  |  |  |
| LightGBM |  |  |  |  |

---

## საბოლოო დასკვნები

საბოლოო ანალიზში შედარდება:

- რომელი feature engineering მიდგომა იყო საუკეთესო
- რომელი feature selection მიდგომა აღმოჩნდა ეფექტური
- რომელი მოდელი underfit-და
- რომელი მოდელი overfit-და
- რომელი pipeline შეირჩა საბოლოო champion მოდელად
- როგორია Kaggle submission score
