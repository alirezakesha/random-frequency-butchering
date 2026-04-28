from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy.fft import fft, fftfreq, ifft
from tqdm import tqdm

PassType = Literal["lowpass", "highpass", "bandpass"]


@dataclass(frozen=True)
class FFTFilter:
    """
    Simple FFT-domain filter (low/high/band pass) applied per series.

    Notes:
    - Frequencies are in Hz if `T` is in seconds (sample period).
    - Filtering is implemented by masking the FFT spectrum, then inverse FFT.
    """

    threshold: float = 5.0
    filter_type: PassType = "highpass"
    T: float = 1 / 256
    width: float = 5.0

    def _filter_1d(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        n = x.shape[0]
        yf = fft(x)
        xf = fftfreq(n, self.T)

        freq_thr = float(self.threshold)
        if self.filter_type == "highpass":
            mask = np.abs(xf) > freq_thr
        elif self.filter_type == "lowpass":
            mask = np.abs(xf) < freq_thr
        elif self.filter_type == "bandpass":
            start = freq_thr
            stop = freq_thr + float(self.width)
            mask = np.logical_and(np.abs(xf) > start, np.abs(xf) < stop)
        else:  # pragma: no cover
            raise ValueError(f"Unknown filter_type: {self.filter_type}")

        return ifft(yf * mask)

    def filter(self, X: np.ndarray) -> np.ndarray:
        """
        Filter a collection of series.

        Accepts:
        - (n_samples, n_timepoints) -> returns same shape
        - (n_samples, n_timepoints, n_channels) -> returns same shape
        """
        X = np.asarray(X)
        if X.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array, got shape {X.shape}")

        out = np.zeros_like(X, dtype=np.float32)

        if X.ndim == 2:
            for i in range(X.shape[0]):
                out[i, :] = self._filter_1d(X[i, :]).real.astype(np.float32)
            return out

        # X.ndim == 3
        n_channels = X.shape[-1]
        for i in range(X.shape[0]):
            for c in range(n_channels):
                out[i, :, c] = self._filter_1d(X[i, :, c]).real.astype(np.float32)
        return out


def _ensure_3d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 2:
        return X[:, :, None]
    if X.ndim == 3:
        return X
    raise ValueError(f"Expected 2D or 3D array, got shape {X.shape}")


def rft_transform(
    x_train: np.ndarray,
    x_test: np.ndarray,
    *,
    n_filters: int = 20,
    filter_type: int = 4,
    thresholds: tuple[int, int] = (0, 128),
    widths: tuple[int, ...] = (5, 10, 15, 20, 25),
    T: float = 1 / 256,
    seed: Optional[int] = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Random Frequency Transform (RFT):
    Create additional channels by applying random FFT-domain filters.

    - If input is 2D: (N, L) -> output is (N, L, n_filters + 1) (includes original as last channel)
    - If input is 3D: (N, L, C) -> output is (N, L, n_filters*C + C) (includes original C channels at end)

    filter_type:
      1 -> lowpass
      2 -> highpass
      3 -> bandpass
      4 -> mixed (randomly choose among low/high/band)
    """
    rng = np.random.default_rng(seed)

    x_train_3d = _ensure_3d(x_train)
    x_test_3d = _ensure_3d(x_test)

    if x_train_3d.shape[1:] != x_test_3d.shape[1:]:
        raise ValueError(
            f"Train/test shapes mismatch: {x_train_3d.shape} vs {x_test_3d.shape}"
        )

    if filter_type == 1:
        pass_types: tuple[PassType, ...] = ("lowpass",)
    elif filter_type == 2:
        pass_types = ("highpass",)
    elif filter_type == 3:
        pass_types = ("bandpass",)
    else:
        pass_types = ("lowpass", "highpass", "bandpass")

    n_samples_train, length, innate_channels = x_train_3d.shape
    n_samples_test = x_test_3d.shape[0]

    out_train = np.zeros((n_samples_train, length, n_filters * innate_channels), dtype=np.float32)
    out_test = np.zeros((n_samples_test, length, n_filters * innate_channels), dtype=np.float32)

    t_min, t_max = thresholds
    with tqdm(total=n_filters, disable=not verbose) as pbar:
        for i in range(n_filters):
            thr = int(rng.integers(t_min, t_max))
            w = int(rng.choice(widths))
            ftype = rng.choice(pass_types)

            filt = FFTFilter(threshold=thr, filter_type=ftype, T=T, width=w)
            tr = filt.filter(x_train_3d)
            te = filt.filter(x_test_3d)

            start = i * innate_channels
            stop = start + innate_channels
            out_train[:, :, start:stop] = tr
            out_test[:, :, start:stop] = te
            pbar.update(1)

    # append original channels at the end
    out_train = np.concatenate([out_train, x_train_3d.astype(np.float32)], axis=-1)
    out_test = np.concatenate([out_test, x_test_3d.astype(np.float32)], axis=-1)
    return out_train, out_test


class RFT:
    """
    sklearn-style wrapper to fit/transform with RFT.

    This is intentionally stateless besides the RNG seed and hyperparams.
    """

    def __init__(
        self,
        *,
        n_filters: int = 20,
        filter_type: int = 4,
        thresholds: tuple[int, int] = (0, 128),
        widths: tuple[int, ...] = (5, 10, 15, 20, 25),
        T: float = 1 / 256,
        seed: Optional[int] = 0,
        verbose: bool = False,
    ) -> None:
        self.n_filters = n_filters
        self.filter_type = filter_type
        self.thresholds = thresholds
        self.widths = widths
        self.T = T
        self.seed = seed
        self.verbose = verbose

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "RFT":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        # We implement transform via rft_transform by using X for both train/test
        Xt, _ = rft_transform(
            X,
            X,
            n_filters=self.n_filters,
            filter_type=self.filter_type,
            thresholds=self.thresholds,
            widths=self.widths,
            T=self.T,
            seed=self.seed,
            verbose=self.verbose,
        )
        return Xt

