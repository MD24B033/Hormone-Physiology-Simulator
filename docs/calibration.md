# Calibration study guide

Use the Calibration page for one increasing, zero-baseline concentration-response series.
It fits the existing three-parameter Hill equation. The fitted curve is a separate
analysis and does not change any endocrine feedback equations or default parameters.

## First run

1. Launch the app and select Calibration. The synthetic example has 12 rows, including
   three check measurements. Download the template and the experiment ZIP.
2. Run `python examples/replay.py hill_experiment.zip` from the repository with the
   package installed. The script checks the data fingerprint and compares recomputed
   coefficients, predictions and residuals with the saved numbers.
3. The synthetic example uses Emax 80, EC50 3 and n 1.4 with deterministic noise.
   Expect estimates near 80.13, 3.02 and 1.41 respectively. This is a software check.

## Working with measurements

Use non-identifying data from a single compatible measurement series. Keep your raw
data, preprocessing record, instrument details and experimental conditions separately.
Save the exact code revision used with each archive. The ZIP includes the original CSV.
Use a local installation for private data and keep exports outside version control.

| CSV column | Meaning |
| --- | --- |
| concentration | Finite nonnegative number in one declared unit |
| response | Finite baseline-corrected measurement in one response unit |
| split | Optional fit or check label. All rows default to fit |
| sigma | Optional positive standard deviation in response units, one per row |

Use a comma delimiter and decimal points. Choose units explicitly. EC50 uses the
concentration unit and Emax uses the response unit. The Hill coefficient is dimensionless.
The tool does no conversion. Decreasing curves or responses with a systematic nonzero
baseline need a different model. A fitted EC50 cannot be assumed to be a binding Kd.

Choose free coefficients and plausible bounds before examining the check set. Fixed
values remain unchanged. Use replicated measurements independently only when justified.
Keep observations from a shared run together when separating training and independent
evaluation data. Repeated tuning against check rows removes their independence.

## Interpretation

The objective minimises squared response residuals divided by sigma squared when
available. Bounds apply in log parameter space. RMSE and MAE are always unweighted.
Review residuals against concentration and repeat the fit from different starting
points. Near-bound solutions, systematic residuals and unstable estimates need review.
The Jacobian diagnostic describes local conditioning only. It cannot prove parameter
identifiability. No confidence intervals or between-run variability are estimated.

Before relying on results, define the intended use, reference analysis and acceptable
errors with a domain collaborator. Compare against independent runs and report failed
fits as well as successes. No independent experimental validation is included here.
