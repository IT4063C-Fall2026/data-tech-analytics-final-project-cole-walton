## Final Results and What I Learned

### Patterns in the surgery data
After cleaning, I had **2,745 surgery records** covering **1974–2026**. Looking only at full years from 2000–2025, **2021** had the most reported surgeries, with **176 cases**. The median player age was **23.0 years**, and pitchers made up **2,518 records (91.7%)**.

The trends were interesting to look at, but I have to be careful with what they mean. These are reported surgeries, not injury rates. For example, I can't say pitching is riskier just because a lot of players in the dataset are pitchers.

### Missing data
Out of the cleaned records, **2,283** had a reported recovery time or one I could calculate from the return date. That left **16.8%** with an unknown recovery time. The median among the documented recoveries was **19.0 months**.

This was probably the hardest part of the dataset for me. Players without return dates can't just be assigned a recovery time of zero. It also means my prediction models are really about players with documented returns, not every player who has surgery.

### How the models did
For machine learning, I used surgeries from **2000–2022** with known positive recovery times, giving me **1,905 usable cases**. I put **1,524** in training and **381** in testing, keeping the same player's records on one side of the split.

The inputs were age, throwing hand, position, playing level, and surgery year. The pipelines handled missing predictor values, scaling, and categorical data. I compared a median baseline, Ridge regression, k-nearest neighbors, and random forest.

**Median baseline** had the lowest cross-validation MAE at **24.52 months**. On the test set, its MAE was **72.28 months**. The simple median baseline had a test MAE of **72.28 months**, so the selected model didn't do noticeably better than the baseline (MAE difference: **+0.00 months**).

I think comparing the model to a basic median prediction is useful because it tells me whether the extra variables are really adding much. Even if the model wins, a prediction can still be several months off for an individual player.

### Overall takeaway
I was able to go from a broad baseball injury idea to a dataset I could clean, graph, and use to test machine-learning models. The main limitation is that the list doesn't have complete recovery information or details like pitch workload, the severity of the injury, and rehab progress. I wouldn't use these results to make medical recommendations or to predict whether a particular player will get injured.

If I worked on this again, my next step would be getting better return-to-play data and adding workload or injury-history variables to see whether the predictions improve.

### Data sources
- [Jon Roegele's Tommy John Surgery List](https://docs.google.com/spreadsheets/d/1gQujXQQGOVNaiuwSN680Hq-FDVsCwvN-3AazykOBON0/edit)
- [Older GitHub analysis/archive](https://github.com/derrickvasquez/Tommy-John-Surgery-Analysis)
