import pandas as pd
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Recreate the full dataset
train = pd.read_parquet(ROOT / "data/train_ciciot.parquet")
test = pd.read_parquet(ROOT / "data/test_ciciot.parquet")

df = pd.concat([train, test], ignore_index=True)

df.to_parquet(
    ROOT / "data/ciciot_sample_5pct.parquet",
    index=False
)

# Create the models folder
(ROOT / "models").mkdir(exist_ok=True)

# Train and save Random Forest
subprocess.run([
    sys.executable,
    "-m", "iot_detector.cli",
    "train",
    "--data", "data/ciciot_sample_5pct.parquet",
    "--out", "models/rf.joblib",
    "--model", "rf",
    "--seed", "42",
    "--evaluate"
], cwd=ROOT, check=True)

print("Model successfully recreated.")





