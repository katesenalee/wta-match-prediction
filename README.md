# Predicting WTA Tennis Matches with Elo Ratings

Can a rating system built only from past match results predict professional women's tennis better than the official WTA rankings?

I built an Elo rating system from scratch in Python, improved it with a shrinking K-factor and surface-specific ratings (hard, clay, grass), and tested it on seasons it had never seen.

## Results

Data: 72,310 WTA matches, 2000–2026. Test set: 9,404 matches from 2023 onward, never used for tuning.

| Model | Accuracy | Log loss ↓ | Brier ↓ |
|---|---|---|---|
| Better-ranked player wins (rule) | 63.3% | 5.067 | 0.367 |
| WTA ranking model (logistic regression) | 63.4% | 0.631 | 0.221 |
| Elo (K=32) | 64.5% | 0.622 | 0.217 |
| Elo + dynamic K + surface | 65.2% | 0.622 | 0.217 |

**Key findings:**
- Elo built only from past results beat a WTA-ranking model by 1.8 points of accuracy (65.2% vs. 63.4%) on 2023+ matches.
- A bootstrap test (2,000 resamples of the test matches) confirmed Elo's log-loss improvement over the ranking model: 0.0086, 95% CI [0.0020, 0.0149], entirely above zero.
- Surface-specific ratings raised accuracy but did not improve log loss, so they helped pick winners without making the probabilities better calibrated.
- The "rule" baseline's huge log loss comes from predicting with 100% certainty: every upset gets the maximum penalty.

## Method

1. **Data:** WTA tour-level match results, 2000 to the present (Jeff Sackmann's open dataset). Walkovers removed; matches sorted into the order they were played.
2. **Time-based split:** train ≤ 2020, validation 2021–2022 (used to pick settings), test 2023+ (used once, at the end).
3. **Baseline:** logistic regression on the log ranking gap.
4. **Elo:** every match's prediction is made *before* that match updates the ratings, so the model never sees the future.
5. **Improvements:** a K-factor that shrinks as a player plays more matches, $K = 250/(n+5)^{0.4}$, and a blend of overall and surface ratings.
6. **Evaluation:** accuracy, log loss, Brier score, a calibration chart and a bootstrap confidence interval.

**Theory note:** the Elo update is one step of stochastic gradient descent on logistic log loss, with K as the learning rate. Elo is an online logistic regression. (The notebook, Step 12, has the derivation.)

## How to run

Open `wta_elo_predictions.ipynb` in Google Colab or Jupyter and run all cells. The notebook downloads the data itself.

```
pip install -r requirements.txt
jupyter notebook wta_elo_predictions.ipynb
```

## Data credit

Match data by Jeff Sackmann / Tennis Abstract, licensed CC BY-NC-SA 4.0. Original: github.com/JeffSackmann/tennis_wta. Backup copy used if the original is unavailable: huggingface.co/datasets/Aneeshers/tennis-sackmann-archive.

## Author

Katherine Sena Lee, Data Theory, UCLA
