#!/usr/bin/env python
# coding: utf-8

# # Arm Injuries in Baseball: Tommy John Surgery
# 
# **Data Science Final Project | University of Cincinnati**
# 
# ## What I'm looking at
# 
# I've always been interested in the injury side of baseball, especially with pitchers. My original idea was to look at different arm injuries and see whether things like pitch counts, velocity, or workload played a role. Once I started looking for data, though, I realized that was probably too much to cover in one project.
# 
# I decided to focus on **Tommy John surgery** instead. There is a public list of players who have had the surgery, and for a lot of them it also includes when they returned to their previous level of baseball. That gave me something specific to analyze.
# 
# The two main questions I wanted to answer were:
# 
# 1. What patterns show up in Tommy John surgery records when I look at year, age, playing level, and throwing hand?
# 2. Can I use some of those player details to estimate how many months it takes to return to the same level after surgery?
# 
# One thing to keep in mind is that my data only includes **documented surgeries**. I can't use it to calculate the risk of getting injured because I don't have information on all the players who *didn't* have surgery. Also, having no return date listed doesn't necessarily mean a player never came back.

# ## Checkpoint #1: Original idea and how it changed
# 
# When I first picked this topic, I was thinking about arm injuries in general. I wanted to compare pitching workload, rest between outings, velocity, and different pitch types to see whether any of them related to injuries. I looked into possible sources like Baseball Savant, Baseball-Reference, FanGraphs, Retrosheet, and injury records.
# 
# The hard part was putting everything together. I would have needed to match pitching stats to actual injury diagnoses, decide which healthy players to compare them against, and account for differences in playing time. I didn't think I could do all of that accurately with the time and data I had.
# 
# So for Checkpoint #2, I narrowed it to documented Tommy John surgeries. It is still related to my original topic, but now I have an actual outcome I can measure: **months to a reported return at the same playing level**.
# 
# I still think workload and velocity would be interesting to study later. They're just not in this dataset, so I'm not going to pretend I tested them.
# 
# **Basic plan:** Find the surgery data, look for trends, clean up problems in the records, build a few prediction models, compare them, and see what the results actually tell me.

# ## Checkpoint #2: Exploring and cleaning the data
# 
# This part is where I got familiar with the dataset. Before trying any machine learning, I wanted to see what information was available, where values were missing, and whether there were any obvious problems. I also made graphs to see if any trends stood out.
# 
# For recovery time, I'm using the months until a **documented return to the same level of baseball**. That isn't necessarily the same as being fully healthy or getting back to the same performance level.

# ### Where the data came from
# 
# My main dataset is [Jon Roegele's Tommy John Surgery List](https://docs.google.com/spreadsheets/d/1gQujXQQGOVNaiuwSN680Hq-FDVsCwvN-3AazykOBON0/edit). I used the **TJ List** tab, which includes player names, surgery dates, ages, positions, throwing hands, playing levels, and return information when it's available.
# 
# I also found an [older GitHub archive](https://github.com/derrickvasquez/Tommy-John-Surgery-Analysis), but some versions of that file don't have the recovery fields I need. So I'm using the main spreadsheet for the actual project.
# 
# The code below looks for `data/tj_surgeries.csv`. If it's missing, the notebook tries to download the spreadsheet. Keeping a saved copy in the GitHub repository is better, since the online list can change.
# 
# There are a couple of limitations from the start. Older surgeries might not have been recorded as completely, and this list doesn't include every baseball player. It also covers Tommy John surgery rather than every possible elbow or shoulder injury.

# In[ ]:


from pathlib import Path
from io import StringIO
import csv
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from IPython.display import display

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 25)
print("pandas:", pd.__version__)


# In[ ]:


DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
DATA_PATH = DATA_DIR / "tj_surgeries.csv"
PRIMARY_URL = ("https://docs.google.com/spreadsheets/d/"
               "1gQujXQQGOVNaiuwSN680Hq-FDVsCwvN-3AazykOBON0/export?format=csv&gid=0")

def has_expected_header(csv_text):
    first_rows = list(csv.reader(StringIO(csv_text)))[:35]
    return any("Player" in row and "TJ Surgery Date" in row and
               "Recovery Time (months)" in row for row in first_rows)

if not DATA_PATH.exists():
    try:
        response = requests.get(PRIMARY_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        response.encoding = "utf-8-sig"
        if not has_expected_header(response.text):
            raise ValueError("No complete TJ List with age/recovery columns in download")
        DATA_PATH.write_text(response.text, encoding="utf-8")
        print(f"Saved full source dataset: {DATA_PATH}")
    except Exception as exc:
        raise FileNotFoundError(
            "The full Tommy John source CSV is required to reproduce this notebook. "
            "From the linked Google Sheet, select the 'TJ List' tab, choose "
            "File > Download > Comma Separated Values (.csv), and save it as "
            "data/tj_surgeries.csv, then rerun. The archived GitHub CSV does not "
            "contain the outcome fields needed for this project."
        ) from exc
else:
    print(f"Using source dataset: {DATA_PATH.resolve()}")


# In[ ]:


def load_raw_surgery_list(path):

    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    header_index = next((i for i, row in enumerate(rows[:35])
                         if "Player" in row and "TJ Surgery Date" in row), None)
    if header_index is None:
        raise ValueError("Could not find columns 'Player' and 'TJ Surgery Date'")
    headers = [col.strip() for col in rows[header_index]]
    n = len(headers)
    records = [(row[:n] + [""] * max(0, n - len(row))) for row in rows[header_index + 1:]
               if any(value.strip() for value in row)]
    df = pd.DataFrame(records, columns=headers)
    df = df.loc[:, ~pd.Index(df.columns).duplicated()].copy()
    df = df.loc[:, [bool(col.strip()) for col in df.columns]].copy()
    df = df.replace(r"^\s*$", np.nan, regex=True)
    df = df.loc[df["Player"].notna()].copy()
    df = df.loc[~df["Player"].astype(str).str.contains(
        "THE TOMMY JOHN SURGERY LIST HAS MOVED", case=False, na=False)].copy()
    df = df.reset_index(drop=True)
    if "Age" not in df.columns or (
        "Recovery Time (months)" not in df.columns and
        "Return Date (same level)" not in df.columns
    ):
        raise ValueError("Source CSV lacks needed age/return fields; use the full TJ List tab.")
    return df

raw = load_raw_surgery_list(DATA_PATH)
print(f"Rows: {len(raw):,}; columns: {len(raw.columns)}")
display(raw.head())
print("Original dtypes:")
display(raw.dtypes.rename("dtype").to_frame())


# In[ ]:


print("Raw missing values (top 15):")
missing = raw.isna().sum().sort_values(ascending=False)
missing_pct = raw.isna().mean().mul(100).round(1)
display(pd.DataFrame({"Missing": missing, "Missing %": missing_pct}).head(15))
print("Entirely duplicated rows:", int(raw.duplicated().sum()))

column_mapping = {
    "Player": "player", "TJ Surgery Date": "surgery_date", "Team": "team",
    "Level": "level", "Majors": "level", "Position": "position",
    "Throws": "throws", "Age": "age", "Return Date (same level)": "return_date",
    "Recovery Time (months)": "recovery_months", "Country": "country",
    "mlbamid": "mlbamid", "Surgeon(s)": "surgeons"
}
eda = raw.rename(columns=column_mapping).copy()
if eda.columns.duplicated().any():
    eda = eda.loc[:, ~eda.columns.duplicated()].copy()
for field in ["player", "surgery_date", "level", "position", "throws", "age",
              "recovery_months", "return_date", "mlbamid"]:
    if field not in eda:
        eda[field] = pd.NA

eda["surgery_date"] = pd.to_datetime(eda["surgery_date"], errors="coerce")
eda["return_date"] = pd.to_datetime(eda["return_date"], errors="coerce")
eda["age"] = pd.to_numeric(eda["age"], errors="coerce")
eda["recovery_months"] = pd.to_numeric(eda["recovery_months"], errors="coerce")
eda["surgery_year"] = eda["surgery_date"].dt.year
eda["player_key"] = eda["player"].astype("string").str.strip().str.casefold()
print("Same player + surgery date repeated:", int(eda.duplicated(["player_key", "surgery_date"]).sum()))
print("Surgery dates that could not be parsed:", int(eda["surgery_date"].isna().sum()))
print("Ages outside plausible 12–60 range:", int(((eda["age"] < 12) | (eda["age"] > 60)).sum()))
print("Nonpositive recovery times:", int((eda["recovery_months"] <= 0).sum()))
print("Recovery times over 60 months (review, not automatically an error):",
      int((eda["recovery_months"] > 60).sum()))


# ### EDA: What do the numbers look like?
# 
# First, I checked for missing values, duplicates, and columns that needed to be turned into dates or numbers. I also made sure not to automatically treat repeated player names as mistakes, since a player can have more than one surgery.
# 
# **Graph 1 — Surgeries by year:** This shows how many surgeries were recorded each year from 2000 through 2025. I left out 2026 because it's an incomplete year in this dataset.

# In[ ]:


annual_counts = (eda.loc[eda["surgery_year"].between(2000, 2025), "surgery_year"]
                   .value_counts().sort_index())
fig, ax = plt.subplots(figsize=(11, 4.5))
if len(annual_counts):
    sns.lineplot(x=annual_counts.index.astype(int), y=annual_counts.values,
                 marker="o", ax=ax)
    ax.set_xticks(list(range(2000, 2026, 2)))
    peak_year = int(annual_counts.idxmax())
    print(f"Highest observed annual count (2000–2025): {peak_year} ({annual_counts.max()} cases)")
else:
    ax.text(.5, .5, "No cases in 2000–2025", ha="center", va="center", transform=ax.transAxes)
ax.set(title="Documented Tommy John surgeries by year (2000–2025)",
       xlabel="Surgery year", ylabel="Number of recorded surgery events")
plt.tight_layout()
plt.show()


# **What I noticed:** In the version of the data I originally ran, **2021 had the most recorded cases from 2000–2025, with 176 surgeries**. I thought it was interesting to see how much the totals changed over time. That said, the graph only shows how many cases were *reported*. It doesn't prove that an individual player became more likely to need surgery. The code will recalculate the counts if the CSV changes.

# **Graph 2 — Age at surgery:** This histogram shows how old players were when they had surgery. I limited the graph to ages 12–60 so it would be easier to read and checked values outside that range separately.

# In[ ]:


age_plot = eda["age"].dropna().loc[lambda s: s.between(12, 60)]
fig, ax = plt.subplots(figsize=(9, 4.5))
if not age_plot.empty:
    sns.histplot(age_plot, bins=range(12, 62, 2), color="steelblue", ax=ax)
    print(f"Median documented age at surgery: {age_plot.median():.1f} years; n={len(age_plot):,}")
else:
    ax.text(.5, .5, "No valid numeric ages", ha="center", transform=ax.transAxes)
ax.set(title="Age of players at Tommy John surgery", xlabel="Age (years)", ylabel="Recorded cases")
plt.tight_layout()
plt.show()


# **What I noticed:** The ages aren't spread evenly across the whole range. In my earlier run, the median age was **23**. That's useful for describing the players in the list, but I'd need the ages of *all* baseball players to know which ages actually have the highest injury risk.

# **Graph 3 — Playing level:** This compares surgery records from different levels, including MLB and the minors. I wanted to see where most of the entries in the dataset were coming from.

# In[ ]:


level_counts = (eda["level"].astype("string").str.strip().str.upper()
                .replace({"": pd.NA}).dropna().value_counts().head(12))
fig, ax = plt.subplots(figsize=(10, 5))
if len(level_counts):
    sns.barplot(x=level_counts.values, y=level_counts.index, ax=ax, color="cadetblue")
    print("Most frequently reported playing level:", level_counts.index[0],
          f"({int(level_counts.iloc[0])} cases)")
else:
    ax.text(.5, .5, "No documented levels", ha="center", transform=ax.transAxes)
ax.set(title="Recorded Tommy John surgeries by level", xlabel="Recorded surgery events", ylabel="Level")
plt.tight_layout()
plt.show()


# **What I noticed:** MLB was the most common level listed in my earlier run (**702 cases**). I wouldn't say that makes MLB the most dangerous level. MLB cases are probably documented more consistently, and there are different numbers of players at each level.

# **Graph 4 — Age and recovery time:** I used a scatterplot to see if older players generally had longer recorded recovery times. This graph only includes players who have both an age and a usable recovery time.

# In[ ]:


recovery_plot = eda.loc[
    eda["age"].between(12, 60) & eda["recovery_months"].gt(0),
    ["age", "recovery_months"]
].dropna().copy()
fig, ax = plt.subplots(figsize=(9, 5))
if not recovery_plot.empty:
    sns.scatterplot(data=recovery_plot, x="age", y="recovery_months", alpha=.45, ax=ax)
    print(f"Cases with known age and recovery: {len(recovery_plot):,}")
    if len(recovery_plot) >= 3 and recovery_plot["age"].nunique() > 1 and recovery_plot["recovery_months"].nunique() > 1:
        print("Spearman correlation (age vs recovery time):",
              round(recovery_plot["age"].corr(recovery_plot["recovery_months"], method="spearman"), 3))
else:
    ax.text(.5, .5, "Recovery values are unavailable", ha="center", transform=ax.transAxes)
ax.set(title="Age vs. documented time to same-level return",
       xlabel="Age at surgery (years)", ylabel="Recovery time (months)")
plt.tight_layout()
plt.show()


# **What I noticed:** In the earlier run, the Spearman correlation was about **-0.004**, which is basically no relationship in these records. I expected there might be more of a pattern, but age by itself doesn't seem to explain much here. Other things like injury severity, playing level, and missing return dates could also affect what we're seeing.

# **Graph 5 — Throwing hand:** This compares the number of recorded surgeries for right-handed and left-handed throwers. I was curious about this because throwing mechanics and arm-side differences come up a lot in baseball discussions.

# In[12]:


hand = eda["throws"].astype("string").str.strip().str.upper()
hand_counts = hand[hand.isin(["R", "L"])].value_counts().reindex(["R", "L"], fill_value=0)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
if hand_counts.sum() > 0:
    sns.barplot(x=["Right-handed", "Left-handed"], y=hand_counts.values,
                ax=ax, color="slateblue")
    print("Among recorded R/L surgery cases:",
          f"R={hand_counts['R']/hand_counts.sum():.1%}, L={hand_counts['L']/hand_counts.sum():.1%}")
else:
    ax.text(.5, .5, "No throwing-hand entries", ha="center", transform=ax.transAxes)
ax.set(title="Recorded Tommy John surgeries by throwing hand",
       xlabel="Throws", ylabel="Recorded surgery events")
plt.tight_layout()
plt.show()


# **What I noticed:** Around **76.6%** of the records with a known left/right throwing hand were right-handed, compared with **23.4%** left-handed in my earlier run. That looks like a big difference, but right-handed players also make up more of the baseball population. So this graph alone can't tell me which group has a higher injury risk.

# ### Data-quality checks
# 
# The next step was checking what I could actually trust in the data. I looked at missing values, unusual ages, really long recovery times, dates that didn't convert correctly, and possible duplicate surgeries.
# 
# **The biggest issue is recovery time.** Some players haven't returned yet, some may never return to the same level, and some just don't have an updated return date in the spreadsheet. I can't treat all of those as the same thing, so I kept unknown outcomes separate.

# In[13]:


quality_cols = ["player", "surgery_date", "age", "position", "level", "throws",
                "return_date", "recovery_months"]
summary = pd.DataFrame({
    "nonmissing": eda[quality_cols].notna().sum(),
    "missing": eda[quality_cols].isna().sum(),
    "missing_pct": (100 * eda[quality_cols].isna().mean()).round(1),
    "data_type_after_parsing": eda[quality_cols].dtypes.astype(str)
})
display(summary.sort_values("missing_pct", ascending=False))

print("Age quartiles / extremes:")
display(eda["age"].describe())
print("Recorded recovery-time quartiles / extremes:")
display(eda["recovery_months"].describe())
print("Possible problematic rows for manual review:")
review_mask = (~eda["age"].isna() & ~eda["age"].between(12, 60)) |               (eda["recovery_months"].notna() & ~eda["recovery_months"].between(0.01, 60))
display(eda.loc[review_mask, ["player", "surgery_date", "age", "recovery_months"]].head(12))


# ### How I cleaned the data
# 
# I made a few changes before using the data for modeling:
# 
# 1. Cleaned up column names and text values so categories like throwing hand were consistent.
# 2. Converted surgery dates and return dates into actual date values, and made age and recovery time numeric.
# 3. Removed rows that didn't identify a player or have a usable surgery date.
# 4. Checked duplicates by player **and** surgery date, since a second surgery isn't automatically a duplicate.
# 5. Flagged unrealistic ages or recovery values. I didn't delete long recoveries just because they looked unusual.
# 6. Left unknown recovery times blank. If a valid same-level return date was available, I calculated the time between surgery and return instead.
# 7. Added surgery year and saved the cleaned dataset for the later modeling steps.
# 
# I tried to avoid removing records unless there was a good reason. Some of the unusual cases could be real, and deleting them would change the results.

# In[14]:


clean = eda.copy()
starting_rows = len(clean)
clean["player"] = clean["player"].astype("string").str.strip()
for col in ["level", "position", "throws"]:
    clean[col] = clean[col].astype("string").str.strip().str.upper()
    clean[col] = clean[col].replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA})

# Need a player and surgery date for the records to be useful.
clean = clean.loc[clean["player"].notna() & clean["surgery_date"].notna()].copy()
removed_unusable = starting_rows - len(clean)

# Check ages that look like data-entry mistakes.
invalid_age = clean["age"].notna() & ~clean["age"].between(12, 60)
clean.loc[invalid_age, "age"] = np.nan
invalid_recovery = clean["recovery_months"].notna() & (clean["recovery_months"] <= 0)
clean.loc[invalid_recovery, "recovery_months"] = np.nan

# Some recovery values are blank even though a return date is available.
valid_elapsed_days = (clean["return_date"] - clean["surgery_date"]).dt.days
can_derive = (clean["recovery_months"].isna() & valid_elapsed_days.gt(0))
clean["recovery_source"] = np.where(clean["recovery_months"].notna(), "reported", "unknown")
clean.loc[can_derive, "recovery_months"] = valid_elapsed_days[can_derive] / 30.4375
clean.loc[can_derive, "recovery_source"] = "derived_from_dates"

# Use the MLBAM ID when possible; otherwise use a cleaned-up name.
clean["player_key"] = clean["player"].str.casefold().str.replace(r"[^a-z0-9]", "", regex=True)
id_values = clean["mlbamid"].astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA})
clean["case_player_key"] = ("id:" + id_values).fillna("name:" + clean["player_key"])
clean = clean.sort_values(["case_player_key", "surgery_date", "recovery_months"],
                          na_position="last")
pre_dedup_rows = len(clean)
clean = clean.drop_duplicates(subset=["case_player_key", "surgery_date"], keep="first").copy()
removed_duplicate_events = pre_dedup_rows - len(clean)

clean["surgery_year"] = clean["surgery_date"].dt.year.astype("Int64")
clean["age"] = clean["age"].astype("Float64")
clean["recovery_months"] = clean["recovery_months"].astype("Float64")
clean["unusually_long_recovery"] = clean["recovery_months"].gt(60).fillna(False)

print(f"Starting records: {starting_rows:,}")
print(f"Dropped records without identifiable player/date: {removed_unusable:,}")
print(f"Removed duplicate surgery events: {removed_duplicate_events:,}")
print(f"Ages converted to missing after anomaly check: {int(invalid_age.sum()):,}")
print(f"Nonpositive recovery values changed to missing: {int(invalid_recovery.sum()):,}")
print(f"Recovery times derived from known return dates: {int(can_derive.sum()):,}")
print(f"Long recovery times (>60 months) flagged for review: {int(clean['unusually_long_recovery'].sum()):,}")
print(f"Cleaned records: {len(clean):,}")

display(clean[["player", "surgery_date", "age", "level", "throws",
               "recovery_months", "recovery_source", "surgery_year"]].head(10))
OUTPUT_CSV = DATA_DIR / "tj_surgeries_cleaned.csv"
clean.to_csv(OUTPUT_CSV, index=False)
print("Saved:", OUTPUT_CSV)


# In[15]:


full_years = clean.loc[clean["surgery_year"].between(2000, 2025)]
annual_clean = full_years.groupby("surgery_year").size().sort_index()
if not annual_clean.empty:
    print(f"2000–2025: {len(full_years):,} documented surgery events")
    print(f"Peak recorded year: {int(annual_clean.idxmax())}, "
          f"{int(annual_clean.max())} events")
print("2026 events currently recorded (partial year):",
      int(clean["surgery_year"].eq(2026).sum()))
print("Age median:", clean["age"].median())
print("Share with reported/derived same-level recovery times:",
      f"{clean['recovery_months'].notna().mean():.1%}")
known_returns = clean.loc[clean["recovery_months"].notna()]
if not known_returns.empty:
    print(f"Median documented same-level recovery: "
          f"{known_returns['recovery_months'].median():.1f} months "
          f"(n={len(known_returns):,}; selected subset)")

print("Additional missing-value rate after cleaning:")
display((clean[["age", "level", "throws", "recovery_months"]].isna()
         .mean().mul(100).round(1).rename("Missing %").to_frame()))


# ### Machine-learning plan from Checkpoint #2
# 
# At this point, my plan was to predict **recovery time in months** for players who have a documented return to the same level. I picked age, throwing hand, position, playing level, and surgery year as possible predictors because they're available around the time of surgery.
# 
# I wanted to try a simple model first and then see if anything more advanced actually did better:
# 
# - **Median baseline:** Predict the same middle recovery time for everyone. This gives the other models something to beat.
# - **Ridge regression:** See whether a fairly simple relationship between the variables and recovery time works.
# - **Random forest:** See if a model that can handle more complicated patterns performs better.
# - **k-nearest neighbors:** Compare players with similar characteristics.
# 
# I planned to compare them using **mean absolute error (MAE)**, which tells me roughly how many months off the predictions are on average.
# 
# There were a few things I knew might be problems. Some players have no recorded recovery time, and recent surgeries haven't had as long for a return to be recorded. There also aren't as many cases for certain positions and playing levels. Another issue is that the data doesn't include things like actual injury severity, rehab progress, or pitching workload, which could matter a lot for recovery.
# 
# To help with that, I planned to look at missing data carefully, keep players with repeat surgeries together when splitting the data, and compare everything to the simple baseline. Even if the models don't predict very well, that would still be worth discussing.

# In[16]:


model_candidate = clean.loc[
    clean["surgery_year"].between(2000, 2022) &
    clean["recovery_months"].notna() &
    clean["recovery_months"].gt(0)
].copy()
features = ["age", "throws", "position", "level", "surgery_year"]
print("Candidate records for same-level return-time regression:", len(model_candidate))
print("Candidate target median, in months:", model_candidate["recovery_months"].median())
print("Predictor missingness in candidate pool:")
display(model_candidate[features].isna().mean().mul(100).round(1))
print("Number of separate players in candidate pool:", model_candidate["case_player_key"].nunique())
print("Note: this cohort excludes players without documented recovery outcomes; it is selected.")


# ## Checkpoint #3: Building and testing the models
# 
# For this checkpoint, I followed the **Ask, Prepare, Process, Analyze, Evaluate, Share** steps we covered in class.
# 
# **Ask:** Can I estimate how long it takes a player to return to the same level after Tommy John surgery using age, position, throwing hand, level, and surgery year?
# 
# The value I'm trying to predict is `recovery_months`. I'm not using player names or return dates as predictors. A return date is part of how the outcome is calculated, so using it as an input would basically give away the answer.
# 
# This is important: the model only uses players with **known return times**. It can't predict whether someone will get hurt, and it can't tell a player when they'll be medically cleared. I'm treating it as a data science exercise, not a medical prediction tool.

# ### Prepare: Picking the rows to use
# 
# For the prediction models, I used surgeries from **2000–2022** instead of including the newest cases. I did that because players who had surgery more recently may still be recovering, so their return information is less complete.
# 
# I kept records that had a positive recovery time and checked the missing values and recovery-time distribution again. This means the model uses fewer rows than the earlier graphs, but I think that's more reasonable than guessing what happened to players without return information.
# 
# The file also needs the full age and return/recovery columns. An older backup of the surgery list wouldn't be enough for this part.

# In[ ]:


from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
import sklearn

print('scikit-learn:', sklearn.__version__)
model_year_min, model_year_max = 2000, 2022
all_eligible_years = clean.loc[clean['surgery_year'].between(model_year_min, model_year_max)].copy()
all_eligible_years['known_recovery'] = all_eligible_years['recovery_months'].notna() & all_eligible_years['recovery_months'].gt(0)
print('Surgeries in mature follow-up years:', len(all_eligible_years))
print('Documented return times:', int(all_eligible_years['known_recovery'].sum()))
print('Return-time coverage:', f"{all_eligible_years['known_recovery'].mean():.1%}")

ml_cases = all_eligible_years.loc[all_eligible_years['known_recovery']].copy()
feature_columns = ['age', 'throws', 'position', 'level', 'surgery_year']
numeric_features = ['age', 'surgery_year']
categorical_features = ['throws', 'position', 'level']

if len(ml_cases) < 60 or ml_cases['player_key'].nunique() < 30:
    raise ValueError(
        f'Only {len(ml_cases)} cases with documented recovery and '
        f"{ml_cases['player_key'].nunique()} distinct players. "
        'Machine learning is not feasible with these data. Verify that you downloaded '
        'the full Jon Roegele Google Sheet (TJ List, not the older GitHub CSV), '
        'with Age and Recovery Time (months)/Return Date (same level) columns.'
    )

print('Recovery months summary:')
display(ml_cases['recovery_months'].describe().rename('months').to_frame())
print('Missing predictor values in training-eligible records (%):')
display((ml_cases[feature_columns].isna().mean() * 100).round(1).to_frame('missing_pct'))
print('Recoveries over 60 months retained for scrutiny:', int(ml_cases['recovery_months'].gt(60).sum()))


# In[ ]:


# Graph 6: how complete is the recovery data each year?
coverage = (all_eligible_years.groupby('surgery_year')['known_recovery']
            .agg(['mean', 'size']).reset_index())
fig, ax = plt.subplots(figsize=(11, 4))
sns.lineplot(data=coverage, x='surgery_year', y='mean', marker='o', ax=ax)
ax.set(title='Share with documented same-level recovery time, by surgery year',
       xlabel='Year of surgery', ylabel='Share with recorded outcome', ylim=(0, 1))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f'{x:.0%}'))
plt.tight_layout()
plt.show()

# Graph 7: what the recovery times look like for usable records.
fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(pd.to_numeric(ml_cases['recovery_months']).astype(float), bins=35, color='steelblue', ax=ax)
ax.set(title='Documented time to same-level return (selected returners)',
       xlabel='Recovery time (months)', ylabel='Number of documented cases')
plt.tight_layout()
plt.show()


# **Graphs 6 and 7:** The first graph checks how often a recovery time is actually available for different surgery years. The second shows the distribution of recovery months for the cases I can use. I wanted to make sure I understood the missing data and the outcome before starting the models.

# ### Process: Splitting and preparing the data
# 
# I used about **80% of the records for training and 20% for testing**. I grouped the split by player so the same person couldn't have one surgery in training and another in testing. That seemed like the fairest way to see how the models perform on players they haven't seen.
# 
# I used scikit-learn pipelines for the preprocessing. Missing numeric values are filled using the training median, while missing categories are labeled `Unknown`. The categorical variables are one-hot encoded so the models can work with them. I used `StandardScaler` for Ridge and random forest, and `MinMaxScaler` for k-nearest neighbors.
# 
# The main reason for putting everything into pipelines was to keep information from the test set out of the cleaning and training steps.

# In[ ]:


# scikit-learn handles these values better after converting the pandas types.
X = ml_cases[feature_columns].copy()
for column in numeric_features:
    X[column] = pd.to_numeric(X[column], errors='coerce').astype('float64')
for column in categorical_features:
    X[column] = X[column].astype('object').where(X[column].notna(), np.nan)
y = pd.to_numeric(ml_cases['recovery_months'], errors='coerce').astype('float64')
groups = ml_cases['player_key'].astype(str)

split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(split.split(X, y, groups=groups))
X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

assert set(groups_train).isdisjoint(set(groups_test)), 'Group leakage detected!'
assert len(X_train) + len(X_test) == len(X)
print(f'Training cases: {len(X_train):,} / {groups_train.nunique():,} players')
print(f'Test cases: {len(X_test):,} / {groups_test.nunique():,} players')
print(f'Overall cases: {len(X):,}; player overlap: {len(set(groups_train) & set(groups_test))}')

def preprocessing(scaler):
    numeric_pipe = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scale', scaler),
    ])
    categorical_pipe = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='constant', fill_value='Unknown', keep_empty_features=True)),
        ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer(transformers=[
        ('numeric', numeric_pipe, numeric_features),
        ('categorical', categorical_pipe, categorical_features),
    ], remainder='drop')

models = {
    'Median baseline': Pipeline([
        ('preprocess', preprocessing(StandardScaler())),
        ('model', DummyRegressor(strategy='median'))]),
    'Ridge regression': Pipeline([
        ('preprocess', preprocessing(StandardScaler())),
        ('model', Ridge(alpha=10.0))]),
    'kNN regression': Pipeline([
        ('preprocess', preprocessing(MinMaxScaler())),
        ('model', KNeighborsRegressor(n_neighbors=9, weights='distance'))]),
    'Random forest': Pipeline([
        ('preprocess', preprocessing(StandardScaler())),
        ('model', RandomForestRegressor(n_estimators=160, max_depth=12,
                                       min_samples_leaf=4, random_state=42,
                                       n_jobs=-1))]),
}
print('Configured models:', ', '.join(models))


# ### Analyze: Trying different models
# 
# I compared four models: the median baseline, Ridge regression, k-nearest neighbors, and random forest. I used cross-validation on the training data to make the comparison more fair, while keeping records from the same player together.
# 
# My main score is **MAE (months)**. Lower is better because it means the predictions are closer to the actual recorded recovery times. I also checked RMSE, since that gives bigger mistakes more weight.
# 
# I didn't want to assume the more complicated model would automatically be the best one. If it can't beat the baseline, that's an important result too.

# In[ ]:


folds = min(5, groups_train.nunique())
if folds < 3:
    raise ValueError('Not enough distinct players for meaningful group-aware cross-validation.')
cv_strategy = GroupKFold(n_splits=folds)
cv_rows = []
for label, estimator in models.items():
    scores = cross_validate(
        estimator, X_train, y_train, groups=groups_train, cv=cv_strategy,
        scoring={'MAE': 'neg_mean_absolute_error', 'RMSE': 'neg_root_mean_squared_error'},
        return_train_score=False, error_score='raise', n_jobs=1
    )
    cv_rows.append({
        'Model': label,
        'CV MAE (months)': -scores['test_MAE'].mean(),
        'CV MAE SD (months)': (-scores['test_MAE']).std(),
        'CV RMSE (months)': -scores['test_RMSE'].mean(),
    })
cv_results = pd.DataFrame(cv_rows).sort_values('CV MAE (months)').reset_index(drop=True)
display(cv_results.round(3))

chosen_model_name = str(cv_results.loc[0, 'Model'])
print('Selected model by TRAINING cross-validation:', chosen_model_name)
print('Selection rule: lowest average CV MAE; test results not used for choosing.')

# Store reproducible evaluation table (not predictions/medical records).
cv_results.to_csv(DATA_DIR / 'checkpoint3_cross_validation.csv', index=False)


# ### Evaluate: Checking the model on new players
# 
# After comparing the training results, I selected the model with the lowest cross-validation MAE and tested it on the held-out players. I also tested the median baseline on that same test set.
# 
# I looked at MAE, RMSE, and R². R² can even be negative if a model does a poor job. I kept the model choice based on cross-validation rather than switching models just because one happened to score better on the test set.

# In[ ]:


chosen_model = clone(models[chosen_model_name]).fit(X_train, y_train)
median_baseline = clone(models['Median baseline']).fit(X_train, y_train)
predicted = chosen_model.predict(X_test)
predicted_baseline = median_baseline.predict(X_test)

def test_metrics(y_true, y_pred, label):
    return {
        'Model': label,
        'Test MAE (months)': mean_absolute_error(y_true, y_pred),
        'Test RMSE (months)': np.sqrt(mean_squared_error(y_true, y_pred)),
        'Test median AE (months)': median_absolute_error(y_true, y_pred),
        'Test R2': r2_score(y_true, y_pred),
    }

results = [test_metrics(y_test, predicted_baseline, 'Median baseline')]
if chosen_model_name != 'Median baseline':
    results.append(test_metrics(y_test, predicted, chosen_model_name))
test_results = pd.DataFrame(results)
display(test_results.round(3))
print('Selected:', chosen_model_name)
print('Test participants were excluded from training and CV by player group.')

if chosen_model_name != 'Median baseline':
    baseline_mae = test_results.loc[test_results['Model'] == 'Median baseline', 'Test MAE (months)'].iloc[0]
    winning_mae = test_results.loc[test_results['Model'] == chosen_model_name, 'Test MAE (months)'].iloc[0]
    print(f'Change vs. baseline test MAE: {baseline_mae - winning_mae:+.2f} months '
          '(positive means selected model has smaller error)')
else:
    print('The baseline won CV: no improvement from the tested complex models was established.')

test_results.to_csv(DATA_DIR / 'checkpoint3_heldout_test.csv', index=False)

plot_results = pd.DataFrame({
    'Actual recovery (months)': y_test.to_numpy(),
    'Predicted recovery (months)': predicted,
})
plot_results['Residual (actual - predicted)'] = (
    plot_results['Actual recovery (months)'] - plot_results['Predicted recovery (months)'])
fig, ax = plt.subplots(figsize=(7, 6))
sns.scatterplot(data=plot_results, x='Actual recovery (months)',
                y='Predicted recovery (months)', alpha=0.55, ax=ax)
lim = max(float(plot_results.max(numeric_only=True).abs().max()), 1)
ax.plot([0, lim], [0, lim], linestyle='--', color='black', linewidth=1, label='Perfect prediction')
ax.legend()
ax.set(title=f'Held-out predictions: {chosen_model_name}')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(plot_results['Residual (actual - predicted)'], bins=30, color='steelblue', ax=ax)
ax.axvline(0, color='black', linestyle='--')
ax.set(title='Test residuals (actual minus predicted)', xlabel='Error (months)')
plt.tight_layout()
plt.show()


# **Graphs 8 and 9:** The actual-versus-predicted graph shows how close the guesses are to the real recovery times. The closer a point is to the diagonal line, the better. The residual graph shows how far off the guesses were. I'm especially interested in whether the models struggle with players who took much longer than usual to return.

# In[ ]:


# Check whether prediction errors differ between pitchers and other players.
error_audit = X_test.copy()
error_audit['abs_error_months'] = np.abs(y_test.to_numpy() - predicted)
error_audit['position_group'] = np.where(error_audit['position'].eq('P'), 'Pitcher', 'Other/unknown')
audit_table = (error_audit.groupby('position_group', dropna=False)['abs_error_months']
               .agg(n='size', MAE_months='mean').reset_index())
print('Test error by recorded position group (small groups are unreliable):')
display(audit_table.round(2))

# Shuffle one feature at a time to see how much the errors change.
# These feature scores can overlap, so I do not treat them as causes.
importance = permutation_importance(
    chosen_model, X_test, y_test, scoring='neg_mean_absolute_error',
    n_repeats=8, random_state=42, n_jobs=1
)
importance_table = pd.DataFrame({
    'Predictor': feature_columns,
    'MAE increase when shuffled (months)': importance.importances_mean,
    'SD': importance.importances_std
}).sort_values('MAE increase when shuffled (months)', ascending=False)
display(importance_table.round(3))
print('Permutation importance is predictive association only, not evidence of causes.')


# ### Share: What the model results mean
# 
# The table above shows how the different models did during cross-validation and how the selected model did on the test players. The next cell writes a short summary using the **scores from the data**, rather than putting in numbers ahead of time.
# 
# The comparison with the median baseline matters most to me. If the more advanced model barely improves on a simple guess, then these player details probably aren't enough to predict recovery very accurately. The missing return dates are another reason to be careful about applying the results to everyone who has Tommy John surgery.

# In[ ]:


from IPython.display import Markdown

snapshot_total = len(clean)
snapshot_start = int(clean["surgery_year"].min())
snapshot_end = int(clean["surgery_year"].max())
returned_n = int(clean["recovery_months"].notna().sum())
recovery_missing_pct = 100 * clean["recovery_months"].isna().mean()
pitcher_n = int(clean["position"].eq("P").sum())
pitcher_pct = 100 * pitcher_n / len(clean)
median_age = float(clean["age"].median())
median_recovery = float(clean.loc[clean["recovery_months"].notna(), "recovery_months"].median())
peak_year = int(annual_clean.idxmax()) if len(annual_clean) else None
peak_n = int(annual_clean.max()) if len(annual_clean) else None
cv_mae = float(cv_results.loc[0, "CV MAE (months)"])
selected_test_mae = float(test_results.loc[test_results["Model"] == chosen_model_name,
                                          "Test MAE (months)"].iloc[0])
baseline_test_mae = float(test_results.loc[test_results["Model"] == "Median baseline",
                                          "Test MAE (months)"].iloc[0])
change_mae = baseline_test_mae - selected_test_mae

performance = (
    f"beat the baseline by **{change_mae:.2f} months** on MAE" if change_mae > 0.01 else
    f"didn't do noticeably better than the baseline (MAE difference: **{change_mae:+.2f} months**)"
)
report = f"""## Final Results and What I Learned

### Patterns in the surgery data
After cleaning, I had **{snapshot_total:,} surgery records** covering **{snapshot_start}–{snapshot_end}**. Looking only at full years from 2000–2025, **{peak_year}** had the most reported surgeries, with **{peak_n:,} cases**. The median player age was **{median_age:.1f} years**, and pitchers made up **{pitcher_n:,} records ({pitcher_pct:.1f}%)**.

The trends were interesting to look at, but I have to be careful with what they mean. These are reported surgeries, not injury rates. For example, I can't say pitching is riskier just because a lot of players in the dataset are pitchers.

### Missing data
Out of the cleaned records, **{returned_n:,}** had a reported recovery time or one I could calculate from the return date. That left **{recovery_missing_pct:.1f}%** with an unknown recovery time. The median among the documented recoveries was **{median_recovery:.1f} months**.

This was probably the hardest part of the dataset for me. Players without return dates can't just be assigned a recovery time of zero. It also means my prediction models are really about players with documented returns, not every player who has surgery.

### How the models did
For machine learning, I used surgeries from **{model_year_min}–{model_year_max}** with known positive recovery times, giving me **{len(ml_cases):,} usable cases**. I put **{len(X_train):,}** in training and **{len(X_test):,}** in testing, keeping the same player's records on one side of the split.

The inputs were age, throwing hand, position, playing level, and surgery year. The pipelines handled missing predictor values, scaling, and categorical data. I compared a median baseline, Ridge regression, k-nearest neighbors, and random forest.

**{chosen_model_name}** had the lowest cross-validation MAE at **{cv_mae:.2f} months**. On the test set, its MAE was **{selected_test_mae:.2f} months**. The simple median baseline had a test MAE of **{baseline_test_mae:.2f} months**, so the selected model {performance}.

I think comparing the model to a basic median prediction is useful because it tells me whether the extra variables are really adding much. Even if the model wins, a prediction can still be several months off for an individual player.

### Overall takeaway
I was able to go from a broad baseball injury idea to a dataset I could clean, graph, and use to test machine-learning models. The main limitation is that the list doesn't have complete recovery information or details like pitch workload, the severity of the injury, and rehab progress. I wouldn't use these results to make medical recommendations or to predict whether a particular player will get injured.

If I worked on this again, my next step would be getting better return-to-play data and adding workload or injury-history variables to see whether the predictions improve.

### Data sources
- [Jon Roegele's Tommy John Surgery List](https://docs.google.com/spreadsheets/d/1gQujXQQGOVNaiuwSN680Hq-FDVsCwvN-3AazykOBON0/edit)
- [Older GitHub analysis/archive](https://github.com/derrickvasquez/Tommy-John-Surgery-Analysis)
"""
display(Markdown(report))
(DATA_DIR / "final_findings.md").write_text(report, encoding="utf-8")
print("Saved final findings to data/final_findings.md")


# ## Prior Feedback and Updates
# 
# **Feedback received:** I don't have any specific peer or instructor comments documented in this notebook. If I receive additional feedback, I'll include it here rather than guessing what someone might have said.
# 
# **Changes based on feedback:** I haven't made changes that I can directly tie to peer or instructor feedback. Most of the updates so far came from working through the data and realizing what was realistic to analyze.
# 
# **What changed since Checkpoint #1:** I started with the broad idea of arm injuries in baseball and narrowed it to Tommy John surgery. I found a public surgery list, made five EDA graphs, and checked the records for missing values, duplicates, and outliers. After that, I added the machine-learning part. I split the data into training and testing sets, used pipelines for cleaning and encoding, and compared four regression approaches. I also added a few graphs to look at the predictions and their errors.
# 
# **Strongest finding:** One thing that stood out was the yearly trend. In the version of the data I first ran, **2021 had 176 reported surgeries**, the highest yearly total from 2000–2025. I also didn't find much of a relationship between age and recovery time in the basic scatterplot. The age/recovery correlation was close to zero, which surprised me a little.
# 
# **Biggest data issue:** Missing recovery information was harder to work with than I expected. In the initial raw check, **49.7%** of recovery-time values were missing. I was able to calculate some of those using valid return dates, which brought missing recovery times down to **16.9%** after cleaning in my earlier run. I didn't fill the rest with guesses, because a missing date could mean several different things.
# 
# **What I'd do next:** If I kept working on this project, I'd want pitching workload, previous injury history, and maybe details about the rehab process. I think those would have a better chance of explaining recovery differences than age and throwing hand alone. I'd also want more complete follow-up data and a way to test the model on surgeries from a later time period.
# 
# Overall, I think the biggest thing I learned is that having a big dataset doesn't necessarily mean you can answer every question with it. Narrowing the topic made the project more manageable, but the missing information still limits what I can conclude.

# ### Before I submit
# 
# - [ ] Make sure `data/tj_surgeries.csv` is saved with the project. It should be the **TJ List** tab from the main spreadsheet.
# - [ ] Run the notebook all the way through and check the model comparison, test scores, and graphs.
# - [ ] Make sure the generated `data/final_findings.md` matches the notebook output.
# - [ ] Update the feedback paragraph if I have actual comments to include.
# - [ ] Upload `source.ipynb`, `source.py`, the data file, and `requirements.txt` to the same GitHub repository as the earlier checkpoints.
# - [ ] Run the conversion cell below after saving the notebook.
# 
# **Python packages used:** pandas, numpy, matplotlib, seaborn, requests, scikit-learn, IPython, jupyter, and nbconvert. The scikit-learn code uses features available in version 1.2 or newer.

# In[ ]:


# Keep this as the LAST notebook cell per the course instructions.
get_ipython().system('jupyter nbconvert --to python source.ipynb')

