# Random Frequency Butchering (RFB)

Random Frequency Transform (RFT) for time-series classification:

1) **RFT**: turn a 1-channel (or multi-channel) signal into a higher-dimensional **multichannel** signal by applying random FFT-domain filters.
2) **MiniRocket/Rocket**: run convolution-based feature extraction on the multichannel output.

This repo includes a reproducible benchmark on the **CinCECGTorso** dataset.

## Notebook tutorial

Start here: `notebooks/RFT_MiniRocket_CinCECGTorso.ipynb`

## Install

### Option A: pip (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

### Option B: conda (more reproducible for Rocket/MiniRocket)

```bash
conda env create -f environment.yml
conda activate rfb
pip install -e .
```

## Run the CinCECGTorso benchmark

RFT + MiniRocket:

```bash
python scripts/benchmark_cincecg_torso.py --n-filters 20 --filter-type 4 --seed 0 --verbose
```

MiniRocket baseline (no RFT):

```bash
python scripts/benchmark_cincecg_torso.py --no-rft --seed 0
```

## Use as a library

```python
import numpy as np
from rfb import rft_transform

# X: (n_samples, length) or (n_samples, length, n_channels)
X_train_rft, X_test_rft = rft_transform(X_train, X_test, n_filters=20, filter_type=4, seed=0)
```

## Project layout

- `src/rfb/`: RFT implementation
- `scripts/`: runnable experiments
- `notebooks/`: tutorials and experiments

