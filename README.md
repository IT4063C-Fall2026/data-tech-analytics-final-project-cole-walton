# Baseball Arm Injuries — Final Data Science Project

## Files
- `source.ipynb`: completed Checkpoint 1 → 3 notebook with EDA, cleaning, ML workflows, and an auto-generated conclusions section.
- `source.py`: Python code exported from the notebook via nbconvert, as required for peer review.
- `requirements.txt`: dependencies.
- `data/`: source CSV goes here; running the notebook generates the cleaned CSV, CV comparison, held-out evaluation, and final findings.

## Important: the original dataset was not included in the uploaded notebook
The attached notebook had saved outputs from an earlier real-data execution, but not the source `data/tj_surgeries.csv`. We have **not** produced model scores from invented data. To get final machine-learning results, download the current public source's **TJ List** tab from https://docs.google.com/spreadsheets/d/1gQujXQQGOVNaiuwSN680Hq-FDVsCwvN-3AazykOBON0/edit and save as `data/tj_surgeries.csv`. The notebook can attempt an automatic download, but it may not work in all environments.

Do not use the older GitHub backup file that lacks `Age` and recovery information. Then run:

```
pip install -r requirements.txt
jupyter notebook source.ipynb
```

In Jupyter choose **Kernel > Restart Kernel and Run All Cells**. Verify there are no exceptions. The final cell converts `source.ipynb` into `source.py`; the code is left as the notebook's last cell exactly as the course requires. It also produces `data/final_findings.md` with computed model metrics, avoiding fictitious scores.

### Study cautions
A surgery case list has no denominator of all players, so it cannot estimate risk. The regression is conditional on a documented same-level return, not a prediction of who returns. Some extreme return times may reflect late documented return dates, and missing outcomes likely are not random.

### Provenance and prior outputs
The earlier user notebook, included before modifications, displayed results for 2,745 cases, 2021 as the peak (176 cases for 2000–2025), a median age of 23 years, a median documented same-level recovery of 19 months, and 16.9% missing recovery months after cleaning. These are from that **previous notebook execution**, not a new execution of the final model. The final notebook recalculates them when you run it on your dataset.
