# Real dataset

- Name: Gas Turbine CO and NOx Emission Data Set
- URL: https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set
- DOI: 10.24432/C5WC95
- Licence: CC BY 4.0 (attribution required: cite the DOI in the report)
- Downloaded: 2026-12-04, files gt_2011.csv ... gt_2015.csv (combined into raw.csv by data/make_raw.py)
- Rows: 36,733 hourly records, 2011-2015, gas turbine in north-western Turkey
- Target: CO (mg/m^3), positive, right-skewed, minimum 0.00
- Dropped: NOX (a second output, not an input)
- Split: first three years train, last two test (the authors' protocol)

## Prior work and how ours differs
- Kaya et al. (2019), "Predicting CO and NOx emissions from gas turbines: novel data and a benchmark PEMS"
- Zeinalipour et al. (2025), arXiv:2501.17865, ML models for CO and NOx prediction
- Both aim to predict emissions accurately. We do not: we use CO only as a real skewed,
  near-zero target to test what squared, absolute and MAPE losses learn, and why
  RMSE, MAE, R^2 and MAPE disagree.
- Kaggle check (2026-12-04): re-uploaded copy at kaggle.com/datasets/muniryadi/gasturbine-co-and-nox-emission-data
  (23 upvotes, 11 notebooks); notebooks predict emissions (e.g. LightGBM), none compare
  squared, absolute and MAPE losses.