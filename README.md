# Campus Parking Predictor (COMP 365)
**Predicting whether a campus parking lot will have an open space, from the parking area, day of the week and time of day.** 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/188QoHZ_zIiOE8J3QoDVwJJijmRMpGZ1g) 

**Team Parallel Perfection, NC A&T State University**

| Member | Role |
|---|---|
| Aniya Teasley | Team Lead and Data Preparation |
| Daiyana Brooks | Data Collection Lead |
| Natalia Smythe | Machine Learning Lead |
| Brianna Williams | Testing and Evaluation Lead |

---

## Important: the data is synthetic

This project uses **synthetic data generated from rules our team wrote**. It is **not** observed NC A&T parking availability, and **Area A, Area B and Area C are placeholder lot names**, not real lots. The results show that the pipeline works. They do **not** show how accurate the model would be on real campus lots. Collecting real observations is the main next step.

---

## Project overview

Students and staff often circle lots looking for a space. Our tool takes three inputs and returns one answer:

| Input | Values |
|---|---|
| `parking_area` | Area A, Area B, Area C (placeholders) |
| `day_of_week` | Monday to Friday |
| `time_of_day` | 08:00, 10:00, 12:00, 14:00, 16:00 |

**Output:** `1` = a space is likely open, `0` = the lot is likely full.

We compare a **majority-class baseline** (always predicts "open") against **three machine learning models**: Decision Tree, Logistic Regression and Random Forest.

---

## Repository contents

| File | What it is |
|---|---|
| `COMP365_Campus_Parking_Predictor_Checkpoint3.ipynb` | Main notebook: data, cleaning, baseline, three models, confusion matrices, validation tests, interactive demo |
| `campus_parking_predictor.py` | Script version of the same pipeline (same settings and results as the notebook) |
| `synthetic_parking_demo.csv` | The synthetic dataset (375 rows) |
| `requirements.txt` | Python dependencies |
| `final_results_chart.png` | Accuracy and balanced accuracy chart for all four approaches (saved by the notebook) |
| `checkpoint_result.png` | Early baseline vs Decision Tree figure (saved by the notebook) |

---

## The data

- **375 rows** = 3 areas × 5 weekdays × 5 time slots × 5 repeats.
- Columns: `parking_area`, `day_of_week`, `time_of_day`, `available`.
- Each label is drawn at random from a probability set by rules we wrote: lots are assumed busier at 10:00 and 12:00, in Area A, and on Tuesdays and Thursdays.
- Generated with a fixed random seed (**365**), so the data is identical every run. The notebook and script both create `synthetic_parking_demo.csv`.
- Class balance: 231 open and 144 full (about 62% open).
- If a file named `parking_observations.csv` is placed next to the notebook or script, it is loaded instead and labeled "TEAM CSV." We did not collect real observations for this project.

**Cleaning and validation:** the pipeline trims text, converts the label to a number, removes rows with missing values and keeps only labels of 0 or 1. Section 9 of the notebook tests these rules on 6 deliberately flawed rows: 3 are kept and 3 removed, and automated checks pass.

---

## Results

All approaches were tested on the same 94 held-out rows.

| Approach | Accuracy | Balanced accuracy | Catches Full | Catches Open | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | 61.7% | 50.0% | 0.0% | 100.0% | 0 | 36 | 0 | 58 |
| Decision Tree | 72.3% | 66.5% | 41.7% | 91.4% | 15 | 21 | 5 | 53 |
| Logistic Regression | 74.5% | 68.8% | 44.4% | 93.1% | 16 | 20 | 4 | 54 |
| **Random Forest** | **76.6%** | **72.1%** | **52.8%** | **91.4%** | 19 | 17 | 5 | 53 |

**What the results mean**
- All three models beat the baseline by about 11 to 15 points of accuracy, so they learn the patterns in our data.
- The models catch only about 42 to 53% of full lots, so they lean toward predicting "open."
- With only 94 test rows, the margin of error is about ±9 points, so the gaps between models could be due to chance. Random Forest is the top performer **in this test**, not a proven winner.
- Because we wrote the rules that generate the labels, the models are largely recovering our own rules.

---

## How to run

### Option 1: Google Colab (no setup)
Click the badge at the top, or open the [Colab notebook](https://colab.research.google.com/drive/188QoHZ_zIiOE8J3QoDVwJJijmRMpGZ1g), then choose **Runtime > Run all**. 

### Demo path (notebook Section 10)
Choose **Random Forest**, **Area A**, **Friday**. In our run, **12:00** predicts LIKELY FULL (about 63% confidence) and changing only the time to **16:00** predicts LIKELY OPEN (about 65% confidence), which matches our assumption that midday is the busiest time. Predictions come from synthetic data and are not real-time availability.

---

## Limitations and responsible AI

- **Data:** synthetic, built from rules we wrote, so results do not show performance on real campus lots.
- **Features:** weather, campus events and schedule changes are not included.
- **Privacy:** we record only whether a lot has space. We do not record license plates, vehicle information or student data.
- **Fairness:** because the data reflects our own assumptions, it may misrepresent lots, days or times with unusual real patterns (for example evening classes or event days), so predictions could be less reliable for them. 

---

## Recommendations and next steps

1. Pilot the tool with real campus observations before relying on it: collect timestamped observations across multiple lots and rerun all three models.
2. Add cross-validation and test on later dates.
3. Test weather and event features.
4. Turn the prediction tool into a simple mobile-friendly app.
