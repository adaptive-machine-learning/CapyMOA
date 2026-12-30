"""Image-Based Drift Detector (IBDD) for data drift."""

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from capymoa.base._seed import resolve_seed

from .base import BaseDataDriftDetector, DataDriftResult


def _mean_squared_deviation(a: np.ndarray, b: np.ndarray) -> float:
    """Mean of the squared element-by-element differences of two windows."""
    return float(np.mean((a - b) ** 2))


class IBDD(BaseDataDriftDetector):
    """Image-Based Drift Detector (IBDD)

    IBDD keeps a reference window and a sliding window with the last
    ``window_size`` observations. The paper views each window as a grayscale
    image. The statistic is the mean squared deviation (MSD) between the two
    windows, element by element: the first row of one against the first row
    of the other, and so on.

    The method:

    * The sliding window starts as a copy of the reference window.
    * The first thresholds are the mean plus and minus two standard
      deviations of the MSD between the reference window and
      ``n_permutations`` shuffles of its rows.
    * Drift is signalled when the last ``n_consecutive`` MSD values are all
      above the upper threshold, or all below the lower threshold.
    * After more than ``update_interval`` steps without a threshold change,
      both thresholds are estimated again (mean plus and minus two standard
      deviations) from the MSD values since the last change.
    * After a drift, the thresholds move around the current MSD value. The
      near one is one standard deviation away. The far one is the mean width
      of all earlier threshold pairs away.

    The reference window is never replaced, unless you call :meth:`fit`
    again. :meth:`reset` goes back to the state right after :meth:`fit`.

    .. important::

        * The MSD uses the raw values, so features with larger scales
          dominate it. Scale the features first if this matters.
        * The thresholds are narrow and are checked on every step. Expect
          false alarms on stationary data, fewer with a larger
          ``n_consecutive``.
        * :meth:`compare` checks one window, without the ``n_consecutive``
          rule. With random data and no drift, it flagged 10 to 40% of the
          windows in our tests. Use :meth:`add_element` to monitor a stream.
        * Rows are compared by position, so their order affects the result. A
          change that keeps the mean and variance of each feature can be
          missed.

    Differences from the paper:

    * The paper says that the window images are normalised before they are
      compared. This detector compares the raw values.
    * Crossing a threshold is strict (``>`` and ``<``, not ``>=`` and
      ``<=``), so a constant stream does not signal drift.
    * When the thresholds are estimated again and a drift is found on the same
      step, the standard deviation is taken over the values before that
      estimate. Taken literally, the paper's pseudo-code takes it over one
      value.

    The behaviour was also checked against the BSD-3 implementation in
    `DFKI-NI/unsupervised-concept-drift-detection
    <https://github.com/DFKI-NI/unsupervised-concept-drift-detection>`_.
    Its results are not the same as these. Its ``n_consecutive_deviations=k``
    needs ``k + 1`` values, so use ``n_consecutive=k + 1`` here. It also
    compares the reference window with itself on the first full window, and
    estimates thresholds from the last ``update_interval`` values, including
    the values from the shuffles.

    Example:
    --------

    >>> import numpy as np
    >>> from capymoa.drift.detectors import IBDD
    >>> rng = np.random.default_rng(42)
    >>> detector = IBDD(window_size=100, random_seed=42)
    >>> detector.fit(rng.normal(0, 1, size=(100, 5)))
    >>> for x in rng.normal(3, 1, size=(100, 5)):
    ...     detector.add_element(x)
    ...     if detector.detected_change():
    ...         print(f"Drift at {detector.idx}")
    ...         break
    Drift at 4

    Reference:
    ----------

    Souza, V. M. A., Parmezan, A. R. S., Chowdhury, F. A., and Mueen, A.
    (2021). Efficient unsupervised drift detector for fast and
    high-dimensional data streams. Knowledge and Information Systems, 63(6),
    1497-1527. https://doi.org/10.1007/s10115-021-01564-6

    """

    IS_UNIVARIATE = False

    def __init__(
        self,
        window_size: int,
        n_consecutive: int = 3,
        n_permutations: int = 20,
        update_interval: int = 50,
        random_seed: int | None = None,
        auto_fit_samples: int | None = None,
    ) -> None:
        """Create an IBDD data drift detector.

        :param window_size: Number of observations in the reference window and
            in the sliding window. At least 2.
        :param n_consecutive: Number of MSD values in a row that must be past
            the same threshold to signal drift. The paper advises more than 1
            and uses 3 in its parameter study.
        :param n_permutations: Number of shuffles of the reference window used
            to estimate the first thresholds. At least 2. The paper uses 20.
        :param update_interval: The thresholds are estimated again after more
            than this number of steps without a change. The paper uses 50.
        :param random_seed: Seed for the shuffles. If ``None``, a seed is drawn
            from NumPy's global random number generator.
        :param auto_fit_samples: Number of initial samples for auto-fit. At
            least *window_size*. The reference window is the last
            *window_size* of them.
        :raises ValueError: If a parameter is out of range.
        """
        for name, value, minimum in (
            ("window_size", window_size, 2),
            ("n_consecutive", n_consecutive, 1),
            ("n_permutations", n_permutations, 2),
            ("update_interval", update_interval, 1),
        ):
            if not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        super().__init__(window_size, auto_fit_samples=auto_fit_samples)
        if auto_fit_samples is not None and auto_fit_samples < window_size:
            raise ValueError("auto_fit_samples must be at least window_size")
        self._n_consecutive = n_consecutive
        self._n_permutations = n_permutations
        self._update_interval = update_interval
        self.random_seed = resolve_seed(random_seed)
        self._initial_thresholds: tuple[float, float] | None = None
        self._upper: float | None = None
        self._lower: float | None = None

    @property
    def upper_threshold(self) -> float | None:
        """Current upper threshold, or ``None`` before fit."""
        return self._upper

    @property
    def lower_threshold(self) -> float | None:
        """Current lower threshold, or ``None`` before fit."""
        return self._lower

    def fit(
        self,
        X: np.ndarray | Any,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        """Set the reference window and estimate the first thresholds.

        The reference is the last :attr:`window_size` rows of *X*. The sliding
        window starts as a copy of it, so every later :meth:`add_element` call
        makes a comparison.

        :param X: Numeric data, shape ``(n_samples,)`` or
            ``(n_samples, n_features)``, with ``n_samples >= window_size``.
        :param feature_names: Optional names for each feature.
        :raises ValueError: If *X* is too short, has more than 2 dimensions,
            or holds values that are not finite numbers.
        """
        values = np.asarray(X, dtype=float)
        if values.ndim not in (1, 2):
            raise ValueError("Reference data must have 1 or 2 dimensions")
        if len(values) < self._window_size:
            raise ValueError(
                f"Reference data needs at least window_size={self._window_size} "
                f"rows, got {len(values)}"
            )
        if not np.isfinite(values).all():
            raise ValueError("Reference data must not contain NaN or infinity")
        super().fit(X, feature_names)

    def _fit(self, X: np.ndarray) -> None:
        self._X_ref = np.array(X[-self._window_size :], dtype=float)
        rng = np.random.default_rng(self.random_seed)
        order = np.arange(self._window_size)
        deviations = []
        for _ in range(self._n_permutations):
            rng.shuffle(order)
            deviations.append(_mean_squared_deviation(self._X_ref, self._X_ref[order]))
        mean, std = np.mean(deviations), np.std(deviations)
        self._initial_thresholds = (float(mean - 2 * std), float(mean + 2 * std))
        self._restart()

    def _restart(self) -> None:
        """Go back to the state right after :meth:`fit`."""
        self._window.clear()
        self._window.extend(self._X_ref)
        self._result = None
        self.in_concept_change = False
        self._lower, self._upper = self._initial_thresholds
        self._width_sum = self._upper - self._lower
        self._width_count = 1
        self._latest: deque[float] = deque(maxlen=self._n_consecutive)
        self._since_change: list[float] = []
        self._step = 0
        self._last_change = 0

    def add_element(self, element: float | np.ndarray) -> None:
        """Add one observation and check for drift.

        :param element: A scalar, or a 1-D array of numeric features.
        :raises RuntimeError: If the detector is not fitted and
            ``auto_fit_samples`` is not set.
        :raises ValueError: If the observation has the wrong number of
            features, or holds values that are not finite numbers.
        """
        element = np.asarray(element, dtype=float).ravel()
        if not np.isfinite(element).all():
            raise ValueError("Observations must not contain NaN or infinity")
        if self._ref_buffer and element.size != self._ref_buffer[0].size:
            raise ValueError(
                f"Expected {self._ref_buffer[0].size} feature(s), got {element.size}"
            )
        super().add_element(element)

    def _test(self, X_ref: np.ndarray, X_test: np.ndarray) -> DataDriftResult:
        """Compare one window with the current thresholds.

        This is what :meth:`compare` returns. It looks at one value only and
        changes no state.
        """
        if X_test.shape != X_ref.shape:
            raise ValueError(
                f"IBDD compares windows of the same shape: the reference is "
                f"{X_ref.shape}, got {X_test.shape}"
            )
        if not np.isfinite(X_test).all():
            raise ValueError("Test data must not contain NaN or infinity")
        deviation = _mean_squared_deviation(X_ref, X_test)
        return DataDriftResult(
            is_drift=not self._lower <= deviation <= self._upper,
            statistic=deviation,
            distance=deviation,
        )

    def _stream_comparison(
        self, X_ref: np.ndarray, X_test: np.ndarray
    ) -> DataDriftResult:
        deviation = _mean_squared_deviation(X_ref, X_test)
        self._latest.append(deviation)
        self._since_change.append(deviation)

        # Estimate the thresholds again after a stable period.
        stable = self._step - self._last_change > self._update_interval
        if stable:
            mean, std = np.mean(self._since_change), np.std(self._since_change)
            self._lower = float(mean - 2 * std)
            self._upper = float(mean + 2 * std)
            self._add_width()

        drift = False
        if len(self._latest) == self._n_consecutive:
            above = min(self._latest) > self._upper
            below = max(self._latest) < self._lower
            drift = above or below
            if drift:
                std = float(np.std(self._since_change))
                width = self._width_sum / self._width_count
                self._upper = deviation + (std if above else width)
                self._lower = deviation - (width if above else std)
                self._add_width()

        if stable or drift:
            self._last_change = self._step
            self._since_change = [deviation]
        self._step += 1

        return DataDriftResult(is_drift=drift, statistic=deviation, distance=deviation)

    def _add_width(self) -> None:
        """Remember the width of the newest threshold pair."""
        self._width_sum += self._upper - self._lower
        self._width_count += 1

    def reset(self, clean_history: bool = False) -> None:
        """Reset the detector state.

        :param clean_history: If ``True``, also clear the reference window and
            detection history. If ``False`` (default), keep them, and go back
            to the state right after :meth:`fit`.
        """
        super().reset(clean_history)
        if self._X_ref is not None:
            self._restart()
        else:
            self._lower = self._upper = self._initial_thresholds = None

    def get_params(self) -> dict[str, Any]:
        return {
            "window_size": self._window_size,
            "n_consecutive": self._n_consecutive,
            "n_permutations": self._n_permutations,
            "update_interval": self._update_interval,
            "random_seed": self.random_seed,
            "auto_fit_samples": self._auto_fit_samples,
        }
