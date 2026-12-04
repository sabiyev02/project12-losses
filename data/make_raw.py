import pandas as pd
frames = [pd.read_csv(f"data/real/raw/gt_{yr}.csv").assign(year=yr) for yr in range(2011, 2016)]
df = pd.concat(frames, ignore_index=True)
df.to_csv("data/real/raw.csv", index=False)
print(df.shape)
print(df.head())