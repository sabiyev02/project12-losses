"""Step 11: raw.csv -> data/real/clean.csv. Run from the repo root: python data/preprocess.py"""
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

TARGET = "CO"
DROP = ["NOX"]                    # leakage: a second output, not an input
TRAIN_YEARS = [2011, 2012, 2013]  # UCI protocol: first 3 years train, last 2 test
log = []                          # every decision, printed at the end and saved

df = pd.read_csv("data/real/raw.csv")
log.append(f"loaded {len(df)} rows, {df.shape[1]} columns")

# 1. duplicates and missing target
n0 = len(df); df = df.drop_duplicates(); log.append(f"dropped {n0 - len(df)} duplicate rows")
n0 = len(df); df = df.dropna(subset=[TARGET]); log.append(f"dropped {n0 - len(df)} rows with missing target")

# 2. cleaning: MAPE needs y > 0 (this removes rows; it does NOT transform y)
n0 = len(df); df = df[df[TARGET] > 0]; log.append(f"dropped {n0 - len(df)} rows with {TARGET} <= 0")

# 3. split BEFORE anything that learns from data (imputation, correlation filter, scaling)
is_train = df["year"].isin(TRAIN_YEARS)
train, test = df[is_train].copy(), df[~is_train].copy()
log.append(f"split by year: train {len(train)} rows {TRAIN_YEARS}, test {len(test)} rows")

# 4. feature removal: leakage, the split column itself, and one of each |r| > 0.95 pair (train only)
feats = [c for c in df.columns if c not in [TARGET, "year"] + DROP]
log.append(f"removed {DROP + ['year']} (leakage / split variable)")
corr = train[feats].corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, bool), k=1))
too_close = [c for c in upper.columns if (upper[c] > 0.95).any()]
feats = [c for c in feats if c not in too_close]
log.append(f"removed {too_close} (|r| > 0.95 with another feature)")

# 5. missing features: fill with the TRAIN median
med = train[feats].median()
log.append(f"filled missing values: {train[feats].isna().sum().sum()} in train, {test[feats].isna().sum().sum()} in test")
train[feats] = train[feats].fillna(med); test[feats] = test[feats].fillna(med)

# 6. encoding: one-hot for text columns (none in the gas turbine data)
cat = [c for c in feats if train[c].dtype == "object"]
if cat:
    train = pd.get_dummies(train, columns=cat, drop_first=True, dtype=float)
    test = pd.get_dummies(test, columns=cat, drop_first=True, dtype=float).reindex(columns=train.columns, fill_value=0)
    feats = [c for c in train.columns if c not in [TARGET, "year"] + DROP]
log.append(f"one-hot encoded {cat}")

# 7. scaling: fit on train only; the target is NOT scaled or transformed
scaler = StandardScaler().fit(train[feats])
train[feats] = scaler.transform(train[feats]); test[feats] = scaler.transform(test[feats])
log.append(f"standardised {len(feats)} features with train mean/std; target left as is")

# 8. save
clean = pd.concat([train[feats + [TARGET]].assign(split="train"),
                   test[feats + [TARGET]].assign(split="test")], ignore_index=True)
clean.to_csv("data/real/clean.csv", index=False)
json.dump({"target": TARGET, "features": feats, "log": log}, open("data/real/clean_meta.json", "w"), indent=2)
print("\n".join(log)); print(clean.shape, clean["split"].value_counts().to_dict())
