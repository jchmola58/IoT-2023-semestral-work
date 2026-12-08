import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

SEED = 42

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "MERGED_CSV"

DATA.mkdir(exist_ok=True)

# 1. Sample 5% from each original CSV file
dfs = []

for i in range(1, 64):
    file = RAW / f"Merged{i:02d}.csv"

    print(f"Processing {file.name}...")

    temp = pd.read_csv(file)
    temp = temp.sample(frac=0.05, random_state=SEED)
    temp["source_file"] = f"Merged{i:02d}"

    dfs.append(temp)

df = pd.concat(dfs, ignore_index=True)

df.to_parquet(DATA / "ciciot_sample_5pct.parquet")

# 2. Create binary target
df["y"] = (df["Label"] != "BENIGN").astype(int)

# 3. Reproduce the original grouped split
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

train_idx, test_idx = next(
    gss.split(df, df["y"], groups=df["source_file"])
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

# 4. Verify the original dataset sizes
assert len(df) == 2_250_961
assert len(train) == 1_767_893
assert len(test) == 483_068

assert not set(train["source_file"]) & set(test["source_file"])

# 5. Save datasets
train.to_parquet(DATA / "train_ciciot.parquet")
test.to_parquet(DATA / "test_ciciot.parquet")

print("\nData preparation completed.")
print("Total records:", len(df))
print("Training records:", len(train))
print("Testing records:", len(test))
print("Training files:", train["source_file"].nunique())
print("Testing files:", test["source_file"].nunique())
