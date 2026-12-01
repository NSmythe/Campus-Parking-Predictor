# Campus Parking Predictor (COMP 365)
**Predicting whether a campus parking lot will have an open space, from the parking area, day of the week and time of day.** 

**Team Parallel Perfection, NC A&T State University**

| Member | Role |
|---|---|
| Aniya Teasley | Team Lead and Data Preparation |
| Daiyana Brooks | Data Collection |
| Natalia Smythe | Machine Learning |
| Brianna Williams | Testing and Evaluation |

---

## Important: the data is synthetic

This project uses synthetic data generated from rules our team created. It is not actual observed parking availability. Area A, Area B, and Area C are placeholder parking lot names, not real campus lots. The results demonstrate that our data preparation, machine learning, and prediction pipeline works with the generated dataset. They do not demonstrate how accurately the system would predict availability in actual campus parking lots. 

---

## Project overview

Students and staff often circle lots looking for a space. Our tool takes three inputs and returns one answer:

| Input | Values |
|---|---|
| `parking_area` | Area A, Area B, Area C (placeholders) |
| `day_of_week` | Monday to Friday |
| `time_of_day` | 08:00, 10:00, 12:00, 14:00, 16:00 |

**Output:** `1` = a space is likely open, `0` = the lot is likely full.

We compare a **majority-class baseline** (which always predicts the most common result) against **three machine learning models**: Decision Tree, Logistic Regression and Random Forest.

---

## Repository contents

| File | What it is |
|---|---|
| `COMP365_Campus_Parking_Predictor_Checkpoint3.ipynb` | Main notebook: data, cleaning, baseline, three models, confusion matrices, validation tests, interactive demo |
| `campus_parking_predictor.py` | Script version of the same pipeline (same settings and results as the notebook) |
| `synthetic_parking_demo.csv` | The synthetic dataset (375 rows) |
| `requirements.txt` | Lists the Python packages needed to run project |
| `final_results_chart.png` | Model performance comparison chart (saved by the notebook) |
| `checkpoint_result.png` | Early baseline vs Decision Tree figure (saved by the notebook) |

---

## Data and Cleaning

The dataset contains 375 observations:

- 231 available (1)
- 144 full (0)

Cleaning results:

| Check | Result |
|---|---:|
| Rows removed for missing or invalid values | 0 |
| Exact repeated rows identified and retained | 241 |
| Clean rows | 375 |

Repeated rows are retained because unique observation IDs are not available to determine whether they represent separate observations.

---

## Model Results

All models were evaluated using the same 94 held-out test observations.

| Model | Accuracy | Balanced Accuracy |
|---|---:|---:|
| Majority Baseline | 61.7% | 50.0% |
| Decision Tree | 72.3% | 66.5% |
| Logistic Regression | 74.5% | 68.8% |
| **Random Forest** | **76.6%** | **72.1%** |

Random Forest achieved the highest accuracy and balanced accuracy in this evaluation. However, these results are based on synthetic data and do not establish performance on actual campus parking conditions.

---

## How to run

### Google Colab

1. Open the notebook using the Colab badge above.
2. Select **Runtime > Run all**.
3. Review the model results and interactive demo.

### Run Locally

1. Download the campus_parking_predictor.py file 
2. Install the required packages
3. Run the Python script:

```
python campus_parking_predictor.py
```

---

## Interactive Demo

The notebook includes an interactive demo where users can select a parking area, weekday, time, and model to receive a prediction.

Example using Random Forest, Area A, and Friday:

| Time | Prediction |
|---|---|
| 12:00 | Likely Full |
| 16:00 | Likely Open |

Predictions are based on synthetic data and do not guarantee actual parking availability. 
