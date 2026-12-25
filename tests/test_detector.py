import inspect

import numpy as np
import pytest

from capymoa.core.moa._cli import cli_str_drift_detector
from capymoa.drift import detectors
from capymoa.drift.base_detector import BaseDriftDetector, MOADriftDetector
from capymoa.drift.detectors.data_drift import BaseDataDriftDetector


def test_from_cli():
    cli = "-a 0.01"
    detector = detectors.ADWIN.from_cli(cli)
    assert isinstance(detector, detectors.ADWIN)
    assert cli_str_drift_detector(detector) == "(ADWINChangeDetector -a 0.01)"


def test_concept_and_data_drift_share_namespace():
    from capymoa.drift.detectors import ADWIN, MMD, KolmogorovSmirnov

    assert ADWIN is detectors.ADWIN
    assert KolmogorovSmirnov is detectors.KolmogorovSmirnov
    assert MMD is detectors.MMD


@pytest.mark.parametrize("detector_name", detectors.__all__)
def test_constructors(detector_name: str):
    detector_cls = getattr(detectors, detector_name)

    if not inspect.isclass(detector_cls) or not issubclass(
        detector_cls, BaseDriftDetector
    ):
        pytest.skip(f"{detector_name} is not a drift detector.")
    if inspect.isabstract(detector_cls):
        pytest.skip(f"{detector_name} is abstract.")

    # Skip any that require positional arguments
    parameters = inspect.signature(detector_cls).parameters
    if any(p.default is inspect.Parameter.empty for p in parameters.values()):
        pytest.skip(f"{detector_name} has required positional arguments.")

    detector = detector_cls()
    assert isinstance(detector, BaseDriftDetector)

    # Test only MOA drift detectors
    if isinstance(detector, MOADriftDetector):
        assert isinstance(detector_cls.from_cli(""), detector_cls)
        assert detector._moa_detector_type is not None, (
            "MOADriftDetector MUST set _moa_detector_type appropriately."
        )
        assert isinstance(detector.moa_detector, detector._moa_detector_type), (
            "MOA detector instance must be of type specified by _moa_detector_type."
        )


def test_requires_fit_flag():
    from capymoa.drift.detectors import ADWIN, KolmogorovSmirnov

    assert ADWIN.REQUIRES_FIT is False
    assert ADWIN().REQUIRES_FIT is False
    assert KolmogorovSmirnov.REQUIRES_FIT is True
    assert KolmogorovSmirnov(window_size=10).REQUIRES_FIT is True


def test_is_fitted_after_explicit_fit():
    import numpy as np

    from capymoa.drift.detectors import KolmogorovSmirnov

    detector = KolmogorovSmirnov(window_size=10)
    assert detector.is_fitted is False
    detector.fit(np.zeros((20, 2)))
    assert detector.is_fitted is True


def test_auto_fit_via_add_element():
    import numpy as np

    from capymoa.drift.detectors import KolmogorovSmirnov

    rng = np.random.default_rng(0)
    detector = KolmogorovSmirnov(window_size=5, auto_fit_samples=10)
    assert detector.REQUIRES_FIT is True
    assert detector.is_fitted is False
    for x in rng.normal(size=(9, 2)):
        detector.add_element(x)
        assert detector.is_fitted is False
    detector.add_element(rng.normal(size=2))
    assert detector.is_fitted is True


def test_add_element_without_reference_raises():
    import numpy as np

    from capymoa.drift.detectors import KolmogorovSmirnov

    detector = KolmogorovSmirnov(window_size=10)
    with pytest.raises(RuntimeError, match="requires reference data"):
        detector.add_element(np.zeros(2))


def test_compare_without_reference_raises():
    import numpy as np

    from capymoa.drift.detectors import KolmogorovSmirnov

    detector = KolmogorovSmirnov(window_size=10)
    with pytest.raises(RuntimeError, match="requires reference data"):
        detector.compare(np.zeros((10, 2)))


# ---------------------------------------------------------------------------
# Data drift detector tests
# ---------------------------------------------------------------------------

# Sanity-check parameters: small windows for speed, lenient thresholds.
_DATA_DRIFT_DETECTORS = [
    ("AndersonDarling", {"window_size": 30}),
    ("BNDM", {"window_size": 30, "threshold": 0.1, "max_depth": 3}),
    ("ChiSquare", {"window_size": 30}),
    ("CramerVonMises", {"window_size": 30}),
    ("D3", {"window_size": 30, "threshold": 0.6, "seed": 0}),
    ("EnergyDistance", {"window_size": 30, "threshold": 0.5}),
    ("Hellinger", {"window_size": 30, "num_bins": 5, "threshold": 0.2}),
    ("IBDD", {"window_size": 30, "random_seed": 0}),
    ("JensenShannon", {"window_size": 30, "num_bins": 5, "threshold": 0.4}),
    ("KLDivergence", {"window_size": 30, "num_bins": 5, "threshold": 0.3}),
    ("KolmogorovSmirnov", {"window_size": 30}),
    ("MMD", {"window_size": 30, "n_permutations": 20, "sigma": 1.0}),
    ("PSI", {"window_size": 30, "num_bins": 5, "threshold": 0.3}),
    ("Wasserstein", {"window_size": 30, "threshold": 0.3}),
]


def _make_detector(name, kwargs):
    cls = getattr(detectors, name)
    return cls(**kwargs)


@pytest.mark.parametrize(
    "name,kwargs", _DATA_DRIFT_DETECTORS, ids=[n for n, _ in _DATA_DRIFT_DETECTORS]
)
def test_data_drift_instantiation(name, kwargs):
    """Every data drift detector can be instantiated and has REQUIRES_FIT=True."""
    det = _make_detector(name, kwargs)
    assert isinstance(det, BaseDataDriftDetector)
    assert det.REQUIRES_FIT is True
    assert det.is_fitted is False


@pytest.mark.parametrize(
    "name,kwargs", _DATA_DRIFT_DETECTORS, ids=[n for n, _ in _DATA_DRIFT_DETECTORS]
)
def test_data_drift_fit_and_detect(name, kwargs):
    """Fit on stable data, stream shifted data, check drift is detected."""
    rng = np.random.default_rng(42)
    n_features = 2
    ws = kwargs["window_size"]

    if name == "ChiSquare":
        ref = rng.choice(["a", "b", "c"], size=(100, n_features), p=[0.5, 0.3, 0.2])
        # Stream enough to fill the window with heavily shifted distribution
        shifted = rng.choice(
            ["a", "b", "c"], size=(ws + 10, n_features), p=[0.05, 0.05, 0.9]
        )
    else:
        ref = rng.normal(0, 1, size=(100, n_features))
        # Large shift (mean=10) to reliably trigger detection
        shifted = rng.normal(10, 1, size=(ws + 10, n_features))

    det = _make_detector(name, kwargs)
    det.fit(ref)
    assert det.is_fitted is True

    for x in shifted:
        det.add_element(x)

    assert det.detection_index, f"{name} should detect drift on shifted data"


@pytest.mark.parametrize(
    "name,kwargs", _DATA_DRIFT_DETECTORS, ids=[n for n, _ in _DATA_DRIFT_DETECTORS]
)
def test_data_drift_get_params_has_auto_fit(name, kwargs):
    """get_params() must include auto_fit_samples."""
    det = _make_detector(name, kwargs)
    params = det.get_params()
    assert "auto_fit_samples" in params
    assert "window_size" in params


@pytest.mark.parametrize(
    "name,kwargs", _DATA_DRIFT_DETECTORS, ids=[n for n, _ in _DATA_DRIFT_DETECTORS]
)
def test_data_drift_warning_zone_is_bool(name, kwargs):
    """detected_warning() must return False (not None) for data drift detectors."""
    det = _make_detector(name, kwargs)
    assert det.detected_warning() is False


# ---------------------------------------------------------------------------
# IBDD keeps state between steps, so it needs its own tests
# ---------------------------------------------------------------------------


def _fitted_ibdd(x_ref, **kwargs):
    detector = detectors.IBDD(window_size=len(x_ref), random_seed=0, **kwargs)
    detector.fit(x_ref)
    return detector


def _detections(detector, stream):
    for x in stream:
        detector.add_element(x)
    return list(detector.detection_index)


def test_ibdd_few_false_alarms_on_stationary_data():
    x = np.random.default_rng(0).normal(size=(2000, 2))
    detector = _fitted_ibdd(x[:1000])
    assert len(_detections(detector, x[1000:])) <= 3


@pytest.mark.parametrize("scale,loc", [(1.0, 3.0), (0.1, 0.0)], ids=["up", "down"])
def test_ibdd_detects_a_sudden_change_soon(scale, loc):
    """A larger MSD crosses the upper threshold, a smaller one the lower."""
    rng = np.random.default_rng(1)
    detector = _fitted_ibdd(rng.normal(size=(100, 5)))
    drifts = _detections(detector, rng.normal(loc, scale, size=(100, 5)))
    assert drifts and drifts[0] <= 50


def test_ibdd_needs_n_consecutive_crossings():
    x_ref = np.random.default_rng(2).normal(size=(50, 2))
    for n_consecutive in (1, 4):
        detector = _fitted_ibdd(x_ref, n_consecutive=n_consecutive)
        far = np.full((n_consecutive, 2), 100.0)
        assert _detections(detector, far) == [n_consecutive]


def test_ibdd_seed_comes_from_numpy_when_not_given():
    np.random.seed(5)
    first = detectors.IBDD(window_size=10)
    np.random.seed(5)
    second = detectors.IBDD(window_size=10)
    assert first.random_seed == second.random_seed
    assert first.get_params()["random_seed"] == first.random_seed


def test_ibdd_constant_stream_is_not_drift():
    detector = _fitted_ibdd(np.ones((20, 3)))
    assert _detections(detector, np.ones((200, 3))) == []


def test_ibdd_reset_goes_back_to_the_fitted_state():
    rng = np.random.default_rng(3)
    x_ref = rng.normal(size=(50, 2))
    stream = np.vstack([rng.normal(size=(200, 2)), rng.normal(3, 1, size=(100, 2))])
    detector = _fitted_ibdd(x_ref)
    thresholds = detector.lower_threshold, detector.upper_threshold
    first = _detections(detector, stream)
    assert first

    detector.reset(clean_history=True)
    assert detector.upper_threshold is None
    detector.fit(x_ref)
    assert _detections(detector, stream) == first

    detector.reset()
    assert (detector.lower_threshold, detector.upper_threshold) == thresholds
    n = detector.idx
    assert _detections(detector, stream)[len(first) :] == [n + i for i in first]


def test_ibdd_compare_does_not_change_state():
    x_ref = np.random.default_rng(4).normal(size=(30, 2))
    detector = _fitted_ibdd(x_ref)
    thresholds = detector.lower_threshold, detector.upper_threshold
    assert detector.compare(x_ref + 10).is_drift
    assert (detector.lower_threshold, detector.upper_threshold) == thresholds
    assert detector.detection_index == []
    with pytest.raises(ValueError, match="same shape"):
        detector.compare(x_ref[:10])


def test_ibdd_reference_is_the_last_window_of_auto_fit():
    x = np.random.default_rng(5).normal(size=(60, 2))
    detector = detectors.IBDD(window_size=40, auto_fit_samples=60)
    _detections(detector, x)
    assert np.array_equal(detector.X_ref, x[-40:])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 1},
        {"window_size": 10.0},
        {"window_size": 10, "n_consecutive": 0},
        {"window_size": 10, "n_permutations": 1},
        {"window_size": 10, "update_interval": 0},
        {"window_size": 10, "auto_fit_samples": 9},
    ],
)
def test_ibdd_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        detectors.IBDD(**kwargs)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_ibdd_invalid_inputs(bad):
    detector = detectors.IBDD(window_size=10)
    with pytest.raises(ValueError, match="at least window_size"):
        detector.fit(np.zeros((9, 2)))
    with pytest.raises(ValueError, match="NaN or infinity"):
        detector.fit(np.full((10, 2), bad))
    assert detector.is_fitted is False

    detector.fit(np.zeros((10, 2)))
    with pytest.raises(ValueError, match="NaN or infinity"):
        detector.add_element(np.array([0.0, bad]))
    with pytest.raises(ValueError, match="Expected 2"):
        detector.add_element(np.zeros(3))
    assert detector.idx == 0

    auto = detectors.IBDD(window_size=10, auto_fit_samples=10)
    auto.add_element(np.zeros(2))
    with pytest.raises(ValueError, match="Expected 2"):
        auto.add_element(np.zeros(3))


# ---------------------------------------------------------------------------
# Reset-then-replay contract: reset() must restore the detector to its
# as-constructed state, so replaying the same input reproduces the same
# flag trace. The MOA-backed detectors inherit a reset() that re-creates
# the MOA object; the pure-Python detectors must clear their own state.
# ---------------------------------------------------------------------------


_RESET_REPLAY_DETECTORS = [
    ("ABCD", {"model_id": "pca", "maximum_absolute_value": 0.2}),
    ("ADWIN", {}),
    ("CUSUM", {}),
    ("DDM", {}),
    ("EDDM", {}),
    ("EWMAChart", {}),
    ("GeometricMovingAverage", {}),
    ("HDDMAverage", {}),
    ("HDDMWeighted", {}),
    ("OPTWIN", {"w_length_max": 200}),
    ("PageHinkley", {}),
    ("RDDM", {}),
    ("SEED", {}),
    ("STEPD", {}),
]


def _replay_trace(detector, stream):
    out = []
    for x in stream:
        detector.add_element(float(x))
        out.append(
            (bool(detector.detected_change()), bool(detector.detected_warning()))
        )
    return out


@pytest.mark.parametrize(
    "name,kwargs", _RESET_REPLAY_DETECTORS, ids=[n for n, _ in _RESET_REPLAY_DETECTORS]
)
def test_reset_then_replay_reproduces_trace(name, kwargs):
    """reset() followed by the same input must reproduce the same trace."""
    rng = np.random.default_rng(1234)
    stream = np.concatenate([rng.normal(0, 1, 600), rng.normal(3, 1, 600)]).astype(
        np.float64
    )

    detector = getattr(detectors, name)(**kwargs)
    first = _replay_trace(detector, stream)
    detector.reset()
    second = _replay_trace(detector, stream)

    assert first == second, (
        f"{name}: replay after reset() diverges from the first pass "
        f"(first difference at index "
        f"{next(i for i, (a, b) in enumerate(zip(first, second)) if a != b)}) - "
        "reset() left stale detector state behind"
    )


@pytest.mark.parametrize(
    "name,kwargs", _RESET_REPLAY_DETECTORS, ids=[n for n, _ in _RESET_REPLAY_DETECTORS]
)
def test_repeated_reset_replay_is_stable(name, kwargs):
    """Replay traces must be identical across successive reset() calls."""
    rng = np.random.default_rng(1234)
    stream = rng.normal(0, 1, 300).astype(np.float64)

    detector = getattr(detectors, name)(**kwargs)
    first_pass = _replay_trace(detector, stream)
    detector.reset()
    second_pass = _replay_trace(detector, stream)
    detector.reset()
    third_pass = _replay_trace(detector, stream)

    assert second_pass == third_pass, (
        f"{name}: replay after a second reset() differs from the replay "
        "after the first - state survives reset() and accumulates"
    )
    assert first_pass == second_pass, (
        f"{name}: replay after reset() differs from the as-constructed trace"
    )


@pytest.mark.parametrize(
    "detector_class", [detectors.IBDD, detectors.KolmogorovSmirnov]
)
def test_data_drift_detector_copies_its_input(detector_class):
    """The caller may use one array for every observation."""

    def run(reuse):
        rng = np.random.default_rng(0)
        reference = rng.normal(size=(30, 1))
        detector = detector_class(window_size=30)
        detector.fit(reference)
        reference[:] = 100
        row = np.zeros(1)
        results = []
        for row[0] in rng.normal(size=60):
            detector.add_element(row if reuse else row.copy())
            if detector.result is not None:
                results.append(detector.result.statistic)
        return results, detector.X_ref.tolist()

    np.random.seed(0)
    expected = run(reuse=False)
    np.random.seed(0)
    assert run(reuse=True) == expected
    assert max(expected[1])[0] < 100


def test_data_drift_auto_fit_copies_its_input():
    detector = detectors.IBDD(window_size=3, auto_fit_samples=3)
    row = np.zeros(1)
    for row[0] in (1, 2, 3):
        detector.add_element(row)
    assert detector.X_ref.ravel().tolist() == [1, 2, 3]


def test_ibdd_fit_after_a_drift_clears_the_drift():
    detector = _fitted_ibdd(np.zeros(3))
    for _ in range(3):
        detector.add_element(1.0)
    assert detector.detected_change()
    history = list(detector.detection_index)

    detector.fit(np.ones(3))
    assert not detector.detected_change()
    assert detector.idx == 3
    assert detector.detection_index == history


@pytest.mark.parametrize(
    "detector_class", [detectors.IBDD, detectors.KolmogorovSmirnov]
)
def test_data_drift_detector_needs_a_feature(detector_class):
    with pytest.raises(ValueError, match="must not be empty"):
        detector_class(window_size=3).fit(np.zeros((3, 0)))
    detector = detector_class(window_size=3, auto_fit_samples=3)
    with pytest.raises(ValueError, match="at least one feature"):
        detector.add_element(np.zeros(0))
