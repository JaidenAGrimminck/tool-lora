# Paired comparisons by catalog condition

The accuracy columns show control → candidate, then their difference and pointwise 95% paired interval. For adapter rows, plain Gemma is the control and D2L is the candidate at the same explicit budget.

| Matched contrast | Random anonymous | Hard named |
|---|---|---|
| Plain: full catalog → names + 32 | 97.625% → 99.5%; +1.875 pp [+0.75, +3.16] | 80.625% → 80.125%; -0.5 pp [-3.68, +2.65] |
| Farhan filtered 4,500 · Names + 32 | 99.5% → 34.75%; -64.75 pp [-68.65, -60.82] | 80.125% → 57.75%; -22.375 pp [-28.75, -16.00] |
| Farhan lower LR 5,000 · Query only | 15.875% → 35.125%; +19.25 pp [+14.60, +23.99] | 47.75% → 49.5%; +1.75 pp [-5.13, +8.71] |
| Farhan lower LR 5,000 · Names only | 13.5% → 33.625%; +20.125 pp [+14.55, +25.63] | 72.125% → 55.875%; -16.25 pp [-22.35, -10.07] |
| Farhan lower LR 5,000 · Names + 32 | 99.5% → 42%; -57.5 pp [-61.77, -53.12] | 80.125% → 58.125%; -22 pp [-28.25, -15.66] |
| Jimmy original 4,000 · Names + 32 | 99.5% → 38.875%; -60.625 pp [-64.95, -56.28] | 80.125% → 61%; -19.125 pp [-25.25, -12.94] |

Each condition contains 800 records from 196 exact-query clusters. The 10,000 bootstrap draws (seed 5470) preserve the paired predictions and all catalogs for each drawn query. The intervals describe query sampling and are not adjusted for multiple comparisons.
