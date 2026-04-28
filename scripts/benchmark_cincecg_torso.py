from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import accuracy_score

from rfb import rft_transform


def _load_cincecg_torso() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Try a few loaders so this script works across environments.
    Returns X_train, y_train, X_test, y_test.
    """
    last_err: Exception | None = None

    # 1) aeon (preferred in 2026 for time series collections)
    try:
        from aeon.datasets import load_classification

        X_train, y_train = load_classification("CinCECGTorso", split="train")
        X_test, y_test = load_classification("CinCECGTorso", split="test")
        return X_train, y_train, X_test, y_test
    except Exception as e:  # noqa: BLE001
        last_err = e

    # 2) sktime UCR/UEA loader
    try:
        from sktime.datasets import load_UCR_UEA_dataset

        X_train, y_train = load_UCR_UEA_dataset("CinCECGTorso", split="train")
        X_test, y_test = load_UCR_UEA_dataset("CinCECGTorso", split="test")
        return X_train, y_train, X_test, y_test
    except Exception as e:  # noqa: BLE001
        last_err = e

    raise RuntimeError(
        "Failed to load CinCECGTorso via aeon or sktime. "
        "Install/update aeon+sktime and ensure dataset download is allowed."
    ) from last_err


def _to_numpy_3d(X: Any) -> np.ndarray:
    """
    Normalize different dataset container formats to ndarray:
    - If already ndarray -> return (ensure 3D)
    - If sktime nested DataFrame -> convert to (n, length, channels)
    """
    if isinstance(X, np.ndarray):
        if X.ndim == 2:
            return X[:, :, None]
        if X.ndim == 3:
            return X
        raise ValueError(f"Unexpected ndarray shape: {X.shape}")

    # sktime nested pandas DataFrame
    try:
        from sktime.datatypes import convert

        X3 = convert(X, from_type="nested_univ", to_type="numpy3D")
        return np.asarray(X3)
    except Exception as e:  # noqa: BLE001
        raise TypeError(
            f"Unsupported X container type: {type(X)}. "
            "If this is an sktime DataFrame, ensure sktime is installed."
        ) from e


@dataclass
class Args:
    n_filters: int
    filter_type: int
    seed: int
    verbose: bool
    use_rft: bool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-filters", type=int, default=20)
    ap.add_argument("--filter-type", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-rft", action="store_true", help="Run MiniRocket baseline without RFT.")
    ns = ap.parse_args()

    args = Args(
        n_filters=ns.n_filters,
        filter_type=ns.filter_type,
        seed=ns.seed,
        verbose=ns.verbose,
        use_rft=not ns.no_rft,
    )

    X_train, y_train, X_test, y_test = _load_cincecg_torso()
    X_train = _to_numpy_3d(X_train)
    X_test = _to_numpy_3d(X_test)

    if args.use_rft:
        X_train, X_test = rft_transform(
            X_train,
            X_test,
            n_filters=args.n_filters,
            filter_type=args.filter_type,
            seed=args.seed,
            verbose=args.verbose,
        )

    # MiniRocket features
    try:
        from aeon.transformations.collection.convolution_based import MiniRocket

        rocket = MiniRocket(random_state=args.seed)
        Xt_train = rocket.fit_transform(X_train, y_train)
        Xt_test = rocket.transform(X_test)
    except Exception:
        # fallback to sktime multivariate minirocket if aeon path differs
        from sktime.transformations.panel.rocket import MiniRocketMultivariate

        rocket = MiniRocketMultivariate(random_state=args.seed)
        Xt_train = rocket.fit_transform(X_train, y_train)
        Xt_test = rocket.transform(X_test)

    clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    clf.fit(Xt_train, y_train)
    y_pred = clf.predict(Xt_test)

    acc = accuracy_score(y_test, y_pred)
    tag = "RFT+MiniRocket" if args.use_rft else "MiniRocket"
    print(f"{tag} accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()

