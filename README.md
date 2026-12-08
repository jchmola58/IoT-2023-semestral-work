# IoT-2023-semestral-work: `iot-detector`

Detect **MALICIOUS vs BENIGN** IoT network traffic records from the
[CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) dataset.
The model is a random forest (the winner of Part II). It reads 39 numeric
traffic features and returns a **probability of MALICIOUS**.

## Reproducing the project

### 1. Installation

Clone or download this repository.

Install the required Python packages:

`pip install -r requirements-lock.txt`

`pip install -e .`

The prepared training and testing datasets are included in the submission. The trained Random Forest model is not included because of the upload size limit.

To recreate the full dataset and the trained model, run:

```
python recreate_model.py
```

After that, the Jupyter notebooks can be executed. Small numerical differences may occur due to the reconstructed dataset's row order.

All notebooks also contain saved outputs for easier review.

The full GitHub repository is available at:

https://github.com/jchmola58/IoT-2023-semestral-work

### 2. Dataset

The project uses the CICIoT2023 dataset.

Official dataset source:
https://www.unb.ca/cic/datasets/iotdataset-2023.html

The original CSV files are not included because of their large size (approximately 8 GB).

Download the 63 merged CSV files and place them in `data/MERGED_CSV/`. The folder should contain Merged01.csv through Merged63.csv.

Run the following command from the project root:

`python prepare_data.py`

The script takes a 5% sample from each CSV file and reproduces the original file-grouped train/test split using random seed 42.

It creates:

- data/ciciot_sample_5pct.parquet
- data/train_ciciot.parquet
- data/test_ciciot.parquet

Expected results:

- Total: 2,250,961 records
- Training: 1,767,893 records (50 files)
- Testing: 483,068 records (13 files)

If the prepared Parquet files are already provided, this step can be skipped.

### 3. Model

If the trained Random Forest is not provided, train it using the production package or the development notebook.

### 4. Notebooks

Run the notebooks in the following order:

1. notebook.ipynb — Problem Definition and Model Development
2. assure_part1.ipynb — Backtesting
3. assure_part2.ipynb — Uncertainty
4. assure_part3.ipynb — Stress testing

The assurance notebooks use the original trained Random Forest and test split. Part II uses the predictions generated in Part I.

The notebooks also contain saved outputs, tables and figures for easier review.

*University project: Model Development Report, Part III (production, option B).*

**For whom:** someone who has records of IoT traffic features (same columns as
CICIoT2023) and wants a first-pass flag for suspicious records, with clear
warnings when the input looks wrong.

**Not for:** deciding which *type* of attack it is; networks very different from
the CICIoT2023 lab; anything where a missed attack has serious cost without a human check.

## What it does

- Trains the Part II model (imputation of missing/infinite values, then random forest).
- Predicts on a table of records. Output columns: `proba_malicious`, `prediction`, `status`, `reason`.
- Checks inputs: missing columns, empty input, text, infinite, missing, out-of-range values and unseen `Protocol Type`.
- Saves and loads models with seed and library versions.

## Install

Python 3.9 or newer.

```bash
git clone https://github.com/jchmola58/IoT-2023-semestral-work.git
cd IoT-2023-semestral-work
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Windows note: if `pytest` or `iot-detector` is "not recognized", use
`python -m pytest` and `python -m iot_detector.cli` instead.

The versions used for the results are in `requirements-lock.txt` and are
saved inside every trained model.

## Quick start (no data needed)

This uses small **synthetic** data, so you can try everything in a minute.

```bash
python -m pytest -v                                         # run the tests
iot-detector demo --out models/demo.joblib                  # train a demo model
iot-detector predict --model models/demo.joblib --input examples/sample_input.csv
```

The last command prints a table. In `examples/sample_input.csv`, one row has an
out-of-range value (it is repaired, with a warning) and one row has an unseen
`Protocol Type` (it is refused). The notebook `notebooks/demo.ipynb` shows the
same steps.

## Use with the real data

The CICIoT2023 data is not in the repo. See [data/README.md](data/README.md).

```bash
iot-detector train --data data/ciciot_sample_5pct.parquet --out models/rf.joblib --evaluate
iot-detector predict --model models/rf.joblib --input your_records.csv --out predictions.csv
```

In Python:

```python
from iot_detector import IoTDetector
det = IoTDetector.load("models/rf.joblib")
result = det.predict(df)       # df has the 39 FEATURES columns
```

Optional: install only the package from the release (no tests, no examples):

```bash
pip install "git+https://github.com/jchmola58/IoT-2023-semestral-work.git@v0.1.0"
```

## Bad inputs

| Input problem | What happens |
|---|---|
| Not a table / no rows / a feature column missing | **Refused** (`ValueError`) |
| `Label`, `y`, `source_file` in the table | Warning, columns **ignored** (never used) |
| Missing, infinite, text or out-of-range value | Warning, set to missing, filled with the training median, row `repaired` |
| More than 20% of a row's features bad | Row **refused** (no probability) |
| `Protocol Type` not seen in training | Row **refused** |
| `strict=True` (or `--strict`) | Any problem raises an error |

## Tests

```bash
pytest -v
```

GitHub Actions runs the same tests after every push (`.github/workflows/ci.yml`).
The tests cover:

1. **Same predictions as Part II.** Part II code is rewritten in plain scikit-learn inside the test; the package must match it to 1e-12. A second test compares against saved real cases (`tests/data/golden_part2.csv`, made by `scripts/make_golden_cases.py`). It is skipped until that file and `models/rf.joblib` exist.
2. **Only inputs known at prediction time.** 39 features, no `Label`/`y`/`source_file`; extra label columns change nothing.
3. **Bad inputs** (table above).
4. **Reproducibility.** Fixed seed 42, same file-grouped split, versions recorded. With `n_jobs=-1` the last digit can differ (about 1e-16) because of parallel summation. With `n_jobs=1` results are identical.
5. **Uncertainty.** See below.
6. **CLI** end to end.

All code was written with AI help (Claude). I do not trust it because of that. I trust it because of these tests.

## Uncertainty (honest version)

- The output is a **probability, not an interval**. No confidence or prediction interval is shown.
- A calibration check (`iot_detector.model.calibration_table`) compares predicted and observed rates.
- Calibration and scores come from files of the **same lab**. New environments can be worse.
- BENIGN is rare (about 2%). Look at BENIGN precision and recall, not only accuracy.
- The default threshold is 0.5. Change `IoTDetector(threshold=...)` if the cost of errors needs it.

## Results (Part II, from the report)

Validation fold inside the training files (random forest): log loss 0.0164,
BENIGN precision / recall / F1 = 0.841 / 0.847 / 0.844.
Real results: log loss: 0.0166, BENIGN precision / recall / F1 = 0.839 / 0.852 / 0.845.

## Limits and monitoring

See [docs/monitoring.md](docs/monitoring.md). Main risks: new attack types, drift,
and one-lab data.

## Layout

```
src/iot_detector/   package (features, validation, model, detector, data, cli)
tests/              pytest tests
notebooks/demo.ipynb
data/README.md      where to get the data (no data in the repo)
scripts/            make_golden_cases.py
docs/monitoring.md
.github/workflows/  CI
```

## Licence

Code: MIT. The CICIoT2023 data has its own terms and is **not** included.
