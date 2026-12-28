"""Tests for the CapyMOA GroCH classifier, internal GNG topology, and events."""

from __future__ import annotations

import copy
import inspect
import logging
import pickle
import threading

import numpy as np
import pytest

import capymoa.classifier as classifier_pkg
import capymoa.cluster as cluster_pkg
from capymoa.base import Classifier
from capymoa.classifier import (
    AdaptiveRandomForestClassifier,
    GroCH,
    HoeffdingTree,
    SGDClassifier,
    StreamingRandomPatches,
    evaluate_classifier,
)
from capymoa.classifier._groch import (
    _moa_euclidean_concept_distance,
    _snapshot_classifier,
)
from capymoa.classifier._groch_gng import (
    _GNG,
    _mahalanobis_distance,
    _per_group_mahalanobis_distance,
    _safe_inv,
)
from capymoa.classifier.events import (
    GroCHDriftEvent,
    GroCHEvent,
    GroCHEvictionEvent,
    GroCHInsertionEvent,
    GroCHRetrievalEvent,
    GroCHWarningStartEvent,
)
from capymoa.cluster import Clustream
from capymoa.core import LabeledInstance
from capymoa.core.io import load_model, save_model
from capymoa.datasets import Electricity, ElectricityTiny, Fried
from capymoa.drift.base_detector import BaseDriftDetector
from capymoa.drift.detectors import (
    ADWIN,
    CUSUM,
    RDDM,
    HDDMWeighted,
    PageHinkley,
)
from capymoa.drift.eval_detector import EvaluateDriftDetector
from capymoa.drift.events import DriftEvent, DriftOrWarningEvent, WarningEvent
from capymoa.drift.monitors import prediction_is_correct
from capymoa.evaluation import prequential_evaluation
from capymoa.evaluation.plot import plot_windowed_results
from capymoa.events import Event, Handler
from capymoa.stream import NumpyStream
from capymoa.stream.drift import AbruptDrift, RecurrentConceptDriftStream
from capymoa.stream.generator import SEA
from capymoa.stream.preprocessing import ClassifierPipeline


def _make_recurring_2d_stream(
    n_per_block: int = 600,
    seed: int = 1,
    noise_rate: float = 0.06,
    n_blocks: int = 5,
) -> tuple[NumpyStream, np.ndarray, np.ndarray]:
    """Create a recurring A -> B -> A -> B -> A stream with inverted P(y|x0) and overlapping x1."""
    rng = np.random.default_rng(seed)
    blocks_x: list[np.ndarray] = []
    blocks_y: list[np.ndarray] = []
    for block_idx in range(n_blocks):
        is_b = block_idx % 2 == 1
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_per_block)
        x0 = signs * rng.uniform(0.4, 2.0, size=n_per_block)
        # Heavy Gaussian overlap (Phi(-0.9/1.3) ~ 24.4% static ambiguity) prevents
        # a single static tree from memorizing both concepts without forgetting.
        x1 = rng.normal(0.9 if is_b else -0.9, 1.3, size=n_per_block)
        yb = ((x0 <= 0.0) if is_b else (x0 > 0.0)).astype(int)
        xb = np.column_stack([x0, x1])
        if noise_rate > 0.0:
            bump = rng.random(n_per_block) < noise_rate
            yb = np.where(bump, yb + 1, yb)
        blocks_x.append(xb)
        blocks_y.append(yb)
    X = np.vstack(blocks_x)
    y = np.concatenate(blocks_y)
    return NumpyStream(X, y), X, y


def test_groch_public_exports_and_defaults():
    """GNG is private to classifier, events live in capymoa.classifier.events, and defaults match CapyMOA."""
    assert "GNG" not in cluster_pkg.__all__
    assert not hasattr(cluster_pkg, "GNG")

    assert "GroCH" in classifier_pkg.__all__
    assert "events" in classifier_pkg.__all__
    for ev_name in (
        "GroCHEvent",
        "GroCHWarningStartEvent",
        "GroCHDriftEvent",
        "GroCHRetrievalEvent",
        "GroCHInsertionEvent",
        "GroCHEvictionEvent",
    ):
        assert ev_name not in classifier_pkg.__all__
        assert hasattr(classifier_pkg.events, ev_name)

    sig = inspect.signature(GroCH.__init__).parameters
    assert sig["random_seed"].default is None
    assert sig["distance_metric"].default == "Euclidean"
    assert sig["gng_max_nodes"].default == 300
    assert sig["max_topology_buffer"].default == 2000


def test_groch_internal_gng_and_mahalanobis_math():
    """Internal _GNG learns bounded topologies, prunes aged edges, and clones cleanly."""
    gng = _GNG(lambda_=5, max_age=20, max_nodes=12)
    rng = np.random.default_rng(42)
    for _ in range(80):
        center = np.array([0.0, 0.0]) if rng.random() < 0.5 else np.array([10.0, 10.0])
        gng.learn_array(center + rng.normal(0.0, 0.1, size=2))

    assert 2 <= gng.n_units <= 12
    assert gng.n_prototypes_created > 0

    cloned = gng.clone()
    protos_before = cloned.prototypes_array.copy()
    for _ in range(15):
        gng.learn_array(np.array([50.0, 50.0]))

    assert np.allclose(cloned.prototypes_array, protos_before)
    assert (
        gng.prototypes_array.shape != cloned.prototypes_array.shape
        or not np.allclose(gng.prototypes_array, cloned.prototypes_array)
    )

    mat = np.array([[2.0, 0.5], [0.5, 1.0]], dtype=np.float64)
    inv_mat = _safe_inv(mat)
    assert np.allclose(mat @ inv_mat, np.eye(2))
    dist = _mahalanobis_distance(
        np.array([1.0, 2.0]), np.array([1.0, 3.0]), np.diag([1.0, 4.0])
    )
    assert dist == pytest.approx(2.0)

    a = np.array([[-1.0, -2.0], [1.0, -2.0], [-1.0, 2.0], [1.0, 2.0]])
    b = np.array([[2.0, 6.0], [4.0, 6.0], [2.0, 10.0], [4.0, 10.0]])
    assert _per_group_mahalanobis_distance(a, b) == pytest.approx(5.0)


def test_groch_deep_graph_save_load_and_deepcopy(tmp_path):
    """Deep GNG graphs (>600 units) and GroCH on Electricity (>6500 steps) save and deepcopy without RecursionError."""
    # 1. Uncapped _GNG grown past 600 connected units (well above default recursion limit ~402)
    gng = _GNG(lambda_=2, max_age=1000, max_nodes=None)
    rng = np.random.default_rng(123)
    for _ in range(1300):
        gng.learn_array(rng.uniform(-5.0, 5.0, size=4))
    assert gng.n_units >= 600

    restored_pickle: _GNG = pickle.loads(pickle.dumps(gng))
    restored_deepcopy: _GNG = copy.deepcopy(gng)
    gng_path = tmp_path / "large_gng.pkl"
    with open(gng_path, "wb") as f:
        save_model(gng, f)
    with open(gng_path, "rb") as f:
        restored_jpickle: _GNG = load_model(f)  # type: ignore[assignment]

    for _ in range(40):
        sample = rng.uniform(-5.0, 5.0, size=4)
        gng.learn_array(sample)
        restored_pickle.learn_array(sample)
        restored_deepcopy.learn_array(sample)
        restored_jpickle.learn_array(sample)

    assert np.allclose(gng.prototypes_array, restored_pickle.prototypes_array)
    assert np.allclose(gng.prototypes_array, restored_deepcopy.prototypes_array)
    assert np.allclose(gng.prototypes_array, restored_jpickle.prototypes_array)

    # 2. GroCH on Electricity past n=6,500 (including uncapped GNG to stress deep graphs in CH)
    elec = Electricity()
    schema = elec.get_schema()
    learner = GroCH(
        schema=schema,
        random_seed=1,
        gng_max_nodes=None,
        max_topology_buffer=2500,
    )
    for _ in range(6600):
        learner.train(elec.next_instance())
    assert len(learner.CH) >= 1

    buf_len_before = len(learner._active_distillator._buffer)
    deepcopied_groch = copy.deepcopy(learner)
    assert len(learner._active_distillator._buffer) == buf_len_before
    assert len(deepcopied_groch._active_distillator._buffer) == buf_len_before

    groch_path = tmp_path / "electricity_6600.pkl"
    with open(groch_path, "wb") as f:
        save_model(learner, f)
    with open(groch_path, "rb") as f:
        loaded_groch: GroCH = load_model(f)  # type: ignore[assignment]

    for _ in range(100):
        inst = elec.next_instance()
        p_orig = learner.predict(inst)
        assert loaded_groch.predict(inst) == p_orig
        assert deepcopied_groch.predict(inst) == p_orig
        assert np.allclose(
            loaded_groch.predict_proba(inst), learner.predict_proba(inst)
        )
        assert np.allclose(
            deepcopied_groch.predict_proba(inst), learner.predict_proba(inst)
        )
        learner.train(inst)
        loaded_groch.train(inst)
        deepcopied_groch.train(inst)


def test_groch_deepcopy_factories_srp_sgd_and_state_isolation():
    """copy.deepcopy handles lambda factories, StreamingRandomPatches, SGDClassifier, and GH/GC identity."""
    stream, _, _ = _make_recurring_2d_stream(n_per_block=500, seed=1, n_blocks=3)
    schema = stream.get_schema()
    instances = [stream.next_instance() for _ in range(1500)]

    # 1. Lambda factory base_learner + populated CH/GH/GC
    groch_lambda = GroCH(
        schema=schema,
        random_seed=1,
        base_learner=lambda: HoeffdingTree(
            schema=schema,
            grace_period=30,
            leaf_prediction="MajorityClass",
            random_seed=1,
        ),
        min_insertion_threshold=60,
        min_w_size_for_drift=1,
        force_early_drifts=True,
        dist_threshold=0.20,
    )
    for inst in instances[:1200]:
        groch_lambda.train(inst)
    assert len(groch_lambda.CH) >= 2
    assert groch_lambda.GH is not None or groch_lambda.GC is not None

    cloned_lambda = copy.deepcopy(groch_lambda)
    assert cloned_lambda.events is not groch_lambda.events
    assert cloned_lambda.get_params().keys() == groch_lambda.get_params().keys()
    if groch_lambda.GH is not None:
        assert any(cloned_lambda.GH is g for g in cloned_lambda.CH)
        assert all(cloned_lambda.GH is not g for g in groch_lambda.CH)
    if groch_lambda.GC is not None:
        assert any(cloned_lambda.GC is g for g in cloned_lambda.CH)
        assert all(cloned_lambda.GC is not g for g in groch_lambda.CH)

    preds_before = [cloned_lambda.predict(inst) for inst in instances[1200:1250]]
    for inst in instances[1200:]:
        groch_lambda.train(inst)
    assert [
        cloned_lambda.predict(inst) for inst in instances[1200:1250]
    ] == preds_before

    # 2. AdaptiveRandomForestClassifier (MOA ensemble learner) + non-serializable SRP check
    groch_arf = GroCH(
        schema=schema,
        random_seed=1,
        base_learner=AdaptiveRandomForestClassifier(
            schema=schema, ensemble_size=5, random_seed=1
        ),
        min_insertion_threshold=50,
        min_w_size_for_drift=2,
        dist_threshold=0.27,
    )
    for inst in instances[:200]:
        groch_arf.train(inst)
    cloned_arf = copy.deepcopy(groch_arf)
    for inst in instances[200:240]:
        assert cloned_arf.predict(inst) == groch_arf.predict(inst)
        cloned_arf.train(inst)
        groch_arf.train(inst)

    # MOA's StreamingRandomPatchesClassifier is not Serializable; once trained,
    # snapshotting raises a clean TypeError instead of a raw Java exception.
    srp = StreamingRandomPatches(schema=schema, ensemble_size=3, random_seed=1)
    srp.train(instances[0])
    with pytest.raises(TypeError, match="Cannot snapshot classifier"):
        _snapshot_classifier(srp)

    # 3. Pure-Python SGDClassifier
    groch_sgd = GroCH(
        schema=schema,
        random_seed=1,
        base_learner=SGDClassifier(
            schema=schema,
            loss="log_loss",
            learning_rate="constant",
            eta0=0.05,
            random_seed=1,
        ),
        min_insertion_threshold=50,
        min_w_size_for_drift=2,
        dist_threshold=0.35,
    )
    for inst in instances[:500]:
        groch_sgd.train(inst)
    cloned_sgd = copy.deepcopy(groch_sgd)
    for inst in instances[500:540]:
        assert cloned_sgd.predict(inst) == groch_sgd.predict(inst)
        cloned_sgd.train(inst)
        groch_sgd.train(inst)


def test_groch_chunked_topology_buffer_50k_stream_and_exact_flush():
    """Chunked max_topology_buffer flushes identically to unbounded buffer and bounds 50k drift-free growth."""
    rng = np.random.default_rng(99)
    # 1. Exact prototype equivalence between chunked (2000) and unbounded (None) flushing
    s_data = rng.normal(0.0, 1.0, size=(4500, 2))
    s_labels = (s_data[:, 0] > 0.0).astype(int)
    stream_a = NumpyStream(s_data, s_labels)
    stream_b = NumpyStream(s_data, s_labels)
    g_chunked = GroCH(
        schema=stream_a.get_schema(), random_seed=1, max_topology_buffer=2000
    )
    g_unbounded = GroCH(
        schema=stream_b.get_schema(), random_seed=1, max_topology_buffer=None
    )
    for _ in range(4500):
        g_chunked.train(stream_a.next_instance())
        g_unbounded.train(stream_b.next_instance())
    assert len(g_chunked._active_distillator._buffer) == 500
    assert len(g_unbounded._active_distillator._buffer) == 4500
    assert np.array_equal(
        g_chunked._active_distillator.prototypes_array,
        g_unbounded._active_distillator.prototypes_array,
    )

    # 2. 50,000 drift-free steps followed by abrupt concept inversion
    x_stable = rng.normal(0.0, 1.0, size=(50_000, 2))
    y_stable = (x_stable[:, 0] + x_stable[:, 1] > 0.0).astype(int)
    flip_mask = rng.random(50_000) < 0.03
    y_stable = np.where(flip_mask, 1 - y_stable, y_stable)

    x_flip = rng.normal(0.0, 1.0, size=(400, 2))
    y_flip = (x_flip[:, 0] + x_flip[:, 1] <= 0.0).astype(int)

    stream = NumpyStream(
        np.vstack([x_stable, x_flip]),
        np.concatenate([y_stable, y_flip]),
    )
    learner = GroCH(schema=stream.get_schema(), random_seed=1)

    for _ in range(50_000):
        learner.train(stream.next_instance())

    # Buffer is flushed every 2,000 vectors during the stable segment, keeping both
    # buffer length and active GNG prototype count strictly bounded before any drift.
    assert len(learner._active_distillator._buffer) < 2000
    assert isinstance(learner._active_distillator.clusterer, _GNG)
    assert learner._active_distillator.clusterer.n_samples_seen >= 46_000
    assert learner._active_distillator.clusterer.n_units <= 300

    for _ in range(400):
        learner.train(stream.next_instance())

    assert len(learner.CH) >= 1
    assert learner.CH[0]["prototypes"].shape[0] <= 300


def test_groch_non_finite_inputs_are_skipped_cleanly():
    """Non-finite vectors are skipped by _GNG and GroCH without corrupting prototypes or retrieval."""
    gng = _GNG(lambda_=3, max_age=50, max_nodes=45)
    rng = np.random.default_rng(5)
    for _ in range(130):
        gng.learn_array(rng.normal(0.0, 1.0, size=3))
    assert gng.n_units >= 30
    before = gng.prototypes_array.copy()
    seen_before = gng.n_samples_seen

    gng.learn_array(np.array([np.nan, 0.5, 1.0]))
    gng.learn_array(np.array([0.1, np.inf, 1.0]))
    gng.learn_array(np.array([-np.inf, 0.2, 0.3]))

    assert gng.n_samples_seen == seen_before
    assert np.all(np.isfinite(gng.prototypes_array))
    assert np.allclose(gng.prototypes_array, before)

    # Full GroCH stream with NaN/Inf injected during stable concept A and during warning before recurrence
    _, X, y = _make_recurring_2d_stream(n_per_block=600, seed=1)
    X_noisy = X.copy()
    X_noisy[120, 0] = np.nan
    X_noisy[250, 1] = np.inf
    X_noisy[1203, 0] = np.nan  # inside warning window on transition back to concept A
    stream = NumpyStream(X_noisy, y)

    learner = GroCH(
        schema=stream.get_schema(),
        random_seed=1,
        base_learner=HoeffdingTree(
            schema=stream.get_schema(),
            grace_period=30,
            leaf_prediction="MajorityClass",
            random_seed=1,
        ),
        min_insertion_threshold=80,
        min_w_size_for_drift=2,
        force_early_drifts=True,
        dist_threshold=0.27,
    )
    prequential_evaluation(stream, learner)

    assert len(learner.CH) == 2
    for group in learner.CH:
        assert np.all(np.isfinite(group["prototypes"]))
    assert len(learner.recurring_drift_index) >= 1


def test_groch_pinned_drift_and_recurrence_beats_hoeffding_tree():
    """Pinned recurring concept runs trigger drifts + recurrence and outperform standalone HoeffdingTree."""
    elec_groch_stream = ElectricityTiny()
    groch_elec = GroCH(
        schema=elec_groch_stream.get_schema(),
        min_w_size_for_drift=2,
        min_insertion_threshold=50,
        random_seed=1,
    )
    res_groch_elec = evaluate_classifier(elec_groch_stream, groch_elec)

    elec_ht_stream = ElectricityTiny()
    ht_elec = HoeffdingTree(schema=elec_ht_stream.get_schema(), random_seed=1)
    res_ht_elec = evaluate_classifier(elec_ht_stream, ht_elec)

    assert groch_elec.detection_index == [182, 454, 907, 1590, 1795, 1984]
    assert groch_elec.recurring_drift_index == [1590, 1984]
    assert res_groch_elec["cumulative"]["accuracy"] == pytest.approx(89.25)
    assert (
        res_groch_elec["cumulative"]["accuracy"]
        > res_ht_elec["cumulative"]["accuracy"] + 5.0
    )

    s_groch, _, _ = _make_recurring_2d_stream(n_per_block=600, seed=1)
    schema_2d = s_groch.get_schema()
    groch = GroCH(
        schema=schema_2d,
        base_learner=HoeffdingTree(
            schema=schema_2d,
            grace_period=30,
            leaf_prediction="MajorityClass",
            random_seed=1,
        ),
        min_w_size_for_drift=2,
        min_insertion_threshold=80,
        force_early_drifts=True,
        dist_threshold=0.27,
        random_seed=1,
    )
    res_groch = prequential_evaluation(s_groch, groch)

    s_ht, _, _ = _make_recurring_2d_stream(n_per_block=600, seed=1)
    ht = HoeffdingTree(
        schema=schema_2d,
        grace_period=30,
        leaf_prediction="MajorityClass",
        random_seed=1,
    )
    res_ht = prequential_evaluation(s_ht, ht)

    assert len(groch.CH) == 2
    assert len(groch.detection_index) >= 4
    assert len(groch.recurring_drift_index) >= 1
    assert res_groch["cumulative"]["accuracy"] > res_ht["cumulative"]["accuracy"] + 12.0


@pytest.mark.parametrize("mode", ["inv_cov", "pre_training_data", "n_matrices"])
def test_groch_mahalanobis_branches_and_eviction(mode: str):
    """Both Mahalanobis branches ('1 matrix only' and 'n Matrices') execute retrieval and group eviction."""
    stream, X, y = _make_recurring_2d_stream(n_per_block=600, seed=1)
    schema = stream.get_schema()

    kwargs: dict[str, object] = {
        "base_learner": HoeffdingTree(
            schema=schema,
            grace_period=30,
            leaf_prediction="MajorityClass",
            random_seed=1,
        ),
        "distance_metric": "Mahalanobis",
        "min_insertion_threshold": 80,
        "min_w_size_for_drift": 2,
        "force_early_drifts": True,
        "max_group_size": 1,
        "always_insert": True,
    }
    if mode == "inv_cov":
        kwargs["number_of_matrices"] = "1 matrix only"
        kwargs["inv_cov"] = np.eye(3, dtype=np.float64)
        kwargs["dist_threshold"] = 0.80
    elif mode == "pre_training_data":
        kwargs["number_of_matrices"] = "1 matrix only"
        kwargs["dist_threshold"] = 0.90
        pre_a = [
            LabeledInstance.from_array(schema, X[i], int(y[i])) for i in range(150)
        ]
        pre_b = [
            LabeledInstance.from_array(schema, X[700 + i], int(y[700 + i]))
            for i in range(150)
        ]
        kwargs["pre_training_data"] = [(pre_a, None), (pre_b, None)]
    else:
        kwargs["number_of_matrices"] = "n Matrices"
        kwargs["dist_threshold"] = 1.05
        kwargs["group_replacement_policy"] = "Least Used Model"

    learner = GroCH(schema=schema, random_seed=1, **kwargs)  # type: ignore[arg-type]
    if mode in ("inv_cov", "pre_training_data"):
        assert learner._inv_cov is not None
        assert learner._inv_cov.shape == (3, 3)

    evictions: list[GroCHEvictionEvent] = []
    retrievals: list[GroCHRetrievalEvent] = []
    learner.events.subscribe(GroCHEvictionEvent, evictions.append)
    learner.events.subscribe(GroCHRetrievalEvent, retrievals.append)

    res = prequential_evaluation(stream, learner)
    assert res["cumulative"]["accuracy"] > 70.0
    assert len(learner.CH) == 2
    assert any(r.group_id is not None and r.group_id >= 0 for r in retrievals)
    assert len(learner.recurring_drift_index) >= 1
    assert len(evictions) >= 1


@pytest.mark.parametrize("detector_kind", ["adwin", "cusum", "page_hinkley", "hddm_w"])
def test_groch_warningless_detectors_and_hddm_weighted(detector_kind: str):
    """ADWIN, CUSUM, and PageHinkley auto-pair ADWIN(0.01) for warnings; HDDMWeighted accepts float inputs."""
    stream, _, _ = _make_recurring_2d_stream(n_per_block=600, seed=1)
    schema = stream.get_schema()
    if detector_kind == "adwin":
        det: BaseDriftDetector = ADWIN()
    elif detector_kind == "cusum":
        det = CUSUM()
    elif detector_kind == "page_hinkley":
        det = PageHinkley()
    else:
        det = HDDMWeighted(drift_confidence=1e-5, warning_confidence=1e-2)

    learner = GroCH(
        schema=schema,
        random_seed=1,
        base_learner=HoeffdingTree(
            schema=schema,
            grace_period=30,
            leaf_prediction="MajorityClass",
            random_seed=1,
        ),
        drift_detection_method=det,
        min_insertion_threshold=80,
        min_w_size_for_drift=1,
        dist_threshold=0.16,
    )
    if detector_kind in ("adwin", "cusum", "page_hinkley"):
        assert isinstance(learner.warning_detector, ADWIN)
        assert learner.warning_detector is not learner.drift_detector

    drift_events: list[GroCHDriftEvent] = []
    learner.events.subscribe(GroCHDriftEvent, drift_events.append)

    res = prequential_evaluation(stream, learner)
    assert res["cumulative"]["accuracy"] > 75.0
    assert len(learner.detection_index) >= 3
    if detector_kind in ("cusum", "page_hinkley", "hddm_w"):
        normal_confirmed = [
            e
            for e in drift_events
            if not e.details.get("was_false_alarm", True)
            and not e.details.get("is_early", True)
        ]
        assert len(normal_confirmed) >= 2
        assert len(learner.CH) == 2
        assert len(learner.recurring_drift_index) >= 1
    else:
        # On Electricity, default ADWIN() triggers normal ADWIN(0.01)-led drifts and populates CH
        elec = Electricity()
        elec_groch = GroCH(
            schema=elec.get_schema(),
            random_seed=1,
            drift_detection_method=ADWIN(),
        )
        elec_events: list[GroCHDriftEvent] = []
        elec_groch.events.subscribe(GroCHDriftEvent, elec_events.append)
        prequential_evaluation(elec, elec_groch, max_instances=4000)
        elec_normal = [
            e
            for e in elec_events
            if not e.details.get("was_false_alarm", True)
            and not e.details.get("is_early", True)
        ]
        assert len(elec_normal) >= 1
        assert len(elec_groch.CH) >= 1


def test_groch_constructor_early_validation():
    """GroCH validates schema, options, inv_cov shape, numeric bounds, and base_learner in __init__."""
    cls_schema = ElectricityTiny().get_schema()
    reg_schema = Fried().get_schema()

    with pytest.raises(ValueError, match="classification"):
        GroCH(schema=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="classification"):
        GroCH(schema=reg_schema)

    with pytest.raises(ValueError, match="distance_metric"):
        GroCH(schema=cls_schema, distance_metric="Cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="number_of_matrices"):
        GroCH(schema=cls_schema, number_of_matrices="2 Matrices")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_replacement_policy"):
        GroCH(schema=cls_schema, group_replacement_policy="LRU")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="priority_of_recurring_classifiers"):
        GroCH(schema=cls_schema, priority_of_recurring_classifiers="Random")  # type: ignore[arg-type]

    # Mahalanobis '1 matrix only' without inv_cov or pre_training_data must fail eagerly
    with pytest.raises(ValueError, match="Mahalanobis"):
        GroCH(
            schema=cls_schema,
            distance_metric="Mahalanobis",
            number_of_matrices="1 matrix only",
        )

    # Wrong-shaped or non-finite inv_cov (ElectricityTiny has 6 features + 1 target = 7)
    with pytest.raises(ValueError, match="inv_cov"):
        GroCH(schema=cls_schema, distance_metric="Mahalanobis", inv_cov=np.eye(3))
    with pytest.raises(ValueError, match="inv_cov"):
        GroCH(schema=cls_schema, distance_metric="Mahalanobis", inv_cov=np.ones(7))
    bad_cov = np.eye(7)
    bad_cov[0, 0] = np.nan
    with pytest.raises(ValueError, match="inv_cov"):
        GroCH(schema=cls_schema, distance_metric="Mahalanobis", inv_cov=bad_cov)

    # Numeric bounds
    with pytest.raises(ValueError, match="gng_lambda"):
        GroCH(schema=cls_schema, gng_lambda=0)
    with pytest.raises(ValueError, match="gng_max_age"):
        GroCH(schema=cls_schema, gng_max_age=0)
    with pytest.raises(ValueError, match="gng_max_nodes"):
        GroCH(schema=cls_schema, gng_max_nodes=1)
    with pytest.raises(ValueError, match="max_topology_buffer"):
        GroCH(schema=cls_schema, max_topology_buffer=1)
    with pytest.raises(ValueError, match="feature_subset"):
        GroCH(schema=cls_schema, feature_subset=[99])

    # Invalid or uncloneable base_learner factory must fail immediately in __init__
    with pytest.raises(TypeError):
        GroCH(schema=cls_schema, base_learner="not_a_classifier")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GroCH(schema=cls_schema, base_learner=lambda: "not_a_classifier")  # type: ignore[arg-type, return-value]

    class _UncloneableClassifier(Classifier):
        def __init__(self, schema):
            super().__init__(schema=schema, random_seed=1)
            self._lock = threading.Lock()

        def train(self, instance):
            pass

        def predict(self, instance):
            return 0

        def predict_proba(self, instance):
            return np.array([0.5, 0.5], dtype=np.float64)

    with pytest.raises(TypeError, match="Cannot snapshot classifier"):
        GroCH(
            schema=cls_schema, base_learner=lambda: _UncloneableClassifier(cls_schema)
        )

    # Non-MOA pure-Python CapyMOA Classifier factory (SGDClassifier) + early warning-less fallback
    s_elec = ElectricityTiny()
    s_schema = s_elec.get_schema()
    sgd_groch = GroCH(
        schema=s_schema,
        random_seed=1,
        base_learner=lambda: SGDClassifier(
            schema=s_schema,
            loss="log_loss",
            learning_rate="constant",
            eta0=0.01,
            random_seed=1,
        ),
        drift_detection_method=ADWIN(delta=0.05),
        min_insertion_threshold=40,
        min_w_size_for_drift=5,
    )
    sgd_res = prequential_evaluation(s_elec, sgd_groch, max_instances=1000)
    assert sgd_res["cumulative"]["accuracy"] > 50.0
    assert len(sgd_groch.detection_index) >= 1


def test_groch_default_electricity_tiny_and_logging(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
):
    """GroCH runs cleanly on ElectricityTiny and logs via Python logging instead of print."""
    stream = ElectricityTiny()
    learner = GroCH(
        schema=stream.get_schema(),
        base_learner=HoeffdingTree(schema=stream.get_schema(), random_seed=1),
        min_w_size_for_drift=2,
        min_insertion_threshold=50,
        console_log_level=2,
        random_seed=1,
    )
    received: list[GroCHEvent] = []
    learner.events.subscribe(GroCHEvent, received.append)

    with caplog.at_level(logging.DEBUG, logger="capymoa.classifier._groch"):
        results = prequential_evaluation(
            stream=stream,
            learner=learner,
            max_instances=1000,
        )
    captured = capsys.readouterr()
    assert "[GroCH" not in captured.out
    assert any("[GroCH" in rec.getMessage() for rec in caplog.records)

    assert results["cumulative"]["accuracy"] > 50.0
    assert str(learner) == "GroCH"
    assert any(isinstance(e, GroCHWarningStartEvent) for e in received)
    assert any(isinstance(e, GroCHDriftEvent) for e in received)

    stream.restart()
    inst = stream.next_instance()
    proba = learner.predict_proba(inst)
    assert proba.shape == (stream.get_schema().get_num_classes(),)
    assert np.isclose(np.sum(proba), 1.0)


def test_groch_moa_snapshot_isolation(monkeypatch: pytest.MonkeyPatch):
    """MOAClassifier snapshots use Java .copy() and never call copy.deepcopy."""

    def _forbid_deepcopy(*_args, **_kwargs):
        raise AssertionError("copy.deepcopy must not be called on MOAClassifier")

    monkeypatch.setattr(copy, "deepcopy", _forbid_deepcopy)

    stream = ElectricityTiny()
    schema = stream.get_schema()
    original = HoeffdingTree(schema=schema, random_seed=1)
    instances = [stream.next_instance() for _ in range(200)]
    for inst in instances[:100]:
        original.train(inst)

    snapshot = _snapshot_classifier(original)
    preds_before = [snapshot.predict(inst) for inst in instances[100:120]]

    for inst in instances[100:]:
        original.train(inst)

    preds_after = [snapshot.predict(inst) for inst in instances[100:120]]
    assert preds_before == preds_after


def test_groch_dual_adwin_detectors():
    """GroCH supports explicit separate warning and drift detectors (e.g. dual ADWIN)."""
    rng = np.random.default_rng(11)
    x1 = rng.normal(0.0, 0.25, size=(400, 2))
    y1 = (x1[:, 0] > 0).astype(int)
    x2 = rng.normal(0.0, 0.25, size=(400, 2))
    y2 = (x2[:, 0] < 0).astype(int)
    stream = NumpyStream(np.vstack([x1, x2]), np.concatenate([y1, y2]))

    learner = GroCH(
        schema=stream.get_schema(),
        base_learner=HoeffdingTree(schema=stream.get_schema(), random_seed=1),
        drift_detection_method=ADWIN(delta=1e-4),
        warning_detection_method=ADWIN(delta=1e-2),
        random_seed=1,
    )
    events: list[GroCHEvent] = []
    learner.events.subscribe(GroCHEvent, events.append)
    results = prequential_evaluation(stream=stream, learner=learner)
    assert results["cumulative"]["accuracy"] > 50.0
    assert any(isinstance(e, GroCHWarningStartEvent) for e in events)
    assert len(learner.detection_index) >= 1


def test_groch_custom_clusterer_topology_learner():
    """GroCH accepts an external CapyMOA Clusterer (e.g. Clustream) as topology_learner."""
    stream = ElectricityTiny()
    schema = stream.get_schema()
    learner = GroCH(
        schema=schema,
        random_seed=1,
        base_learner=HoeffdingTree(schema=schema, random_seed=1),
        topology_learner=Clustream(schema=schema),
        include_target_in_topology=False,
        min_w_size_for_drift=2,
        min_insertion_threshold=50,
    )
    results = prequential_evaluation(stream=stream, learner=learner, max_instances=600)
    assert results["cumulative"]["accuracy"] > 50.0


def test_groch_events_and_logs_contract():
    """GroCH emits public CapyMOA events in causal order with updated state."""

    class _UnrelatedEvent(Event):
        pass

    class _RecorderHandler(Handler):
        def __init__(self) -> None:
            self.seen: list[tuple[GroCHEvent, int, list[int], list[int]]] = []

        def attach_with(self, dispatcher):
            dispatcher.subscribe(GroCHEvent, self._on_event)
            return self

        def _on_event(self, event: GroCHEvent) -> None:
            self.seen.append(
                (
                    event,
                    learner.last_drift_at,
                    list(learner.detection_index),
                    list(learner.warning_index),
                )
            )

    stream = ElectricityTiny()
    learner = GroCH(
        schema=stream.get_schema(),
        base_learner=HoeffdingTree(schema=stream.get_schema(), random_seed=1),
        min_insertion_threshold=10,
        min_w_size_for_drift=1,
        random_seed=1,
    )

    assert GroCHEvent not in GroCH.emits
    assert set(GroCH.emits) == {
        GroCHWarningStartEvent,
        GroCHDriftEvent,
        GroCHRetrievalEvent,
        GroCHInsertionEvent,
        GroCHEvictionEvent,
    }
    with pytest.raises(ValueError, match="never emitted here"):
        learner.events.subscribe(_UnrelatedEvent, lambda _e: None)

    handler = _RecorderHandler().attach_with(learner.events)
    prequential_evaluation(stream=stream, learner=learner, max_instances=2000)

    assert handler.seen
    for event, last_drift_at, det_idx, warn_idx in handler.seen:
        if isinstance(event, GroCHWarningStartEvent):
            assert warn_idx[-1] == event.instance_index
        elif isinstance(event, GroCHDriftEvent):
            assert last_drift_at == event.instance_index
            if not event.details.get("was_false_alarm", True):
                assert det_idx[-1] == event.instance_index

    by_idx: dict[int, list[str]] = {}
    for event, _, _, _ in handler.seen:
        if isinstance(
            event, (GroCHDriftEvent, GroCHRetrievalEvent, GroCHInsertionEvent)
        ):
            by_idx.setdefault(event.instance_index, []).append(type(event).__name__)

    retrieval_steps = [
        names for names in by_idx.values() if "GroCHRetrievalEvent" in names
    ]
    assert retrieval_steps, "Expected at least one non-early drift retrieval event"
    for names in retrieval_steps:
        assert names.index("GroCHDriftEvent") < names.index("GroCHRetrievalEvent")
        if "GroCHInsertionEvent" in names:
            assert names.index("GroCHRetrievalEvent") < names.index(
                "GroCHInsertionEvent"
            )

    stream2 = ElectricityTiny()
    early_proto_learner = GroCH(
        schema=stream2.get_schema(),
        base_learner=HoeffdingTree(schema=stream2.get_schema(), random_seed=1),
        min_w_size_for_drift=1,
        min_topology_size_for_drift=999,
        random_seed=1,
    )
    drift_events: list[GroCHDriftEvent] = []
    early_proto_learner.events.subscribe(GroCHDriftEvent, drift_events.append)
    prequential_evaluation(
        stream=stream2, learner=early_proto_learner, max_instances=2000
    )
    assert any(
        e.event_type == "EARLY_DRIFT_2 - NOT ENOUGH PROTOTYPES" for e in drift_events
    )


class _PurePythonDetector(BaseDriftDetector):
    """Minimal pure-Python BaseDriftDetector for testing non-MOA detector resets."""

    def __init__(self) -> None:
        super().__init__()
        self._step_in_concept = 0

    def reset(self, clean_history: bool = False) -> None:
        super().reset(clean_history=clean_history)
        self._step_in_concept = 0

    def add_element(self, element: float) -> None:
        self.idx += 1
        self.data.append(element)
        self._step_in_concept += 1
        self.in_warning_zone = 200 <= self._step_in_concept < 220
        self.in_concept_change = self._step_in_concept >= 220
        if self.in_warning_zone:
            self.warning_index.append(self.idx)
        if self.in_concept_change:
            self.detection_index.append(self.idx)


@pytest.mark.parametrize("detector_kind", ["rddm", "dual_adwin", "pure_python"])
def test_groch_underlying_detector_events_and_indices(detector_kind: str):
    """Underlying CapyMOA detectors keep live .events, .detection_index, .warning_index, and .idx."""
    rng = np.random.default_rng(19)
    blocks_x, blocks_y = [], []
    for i in range(4):
        xb = rng.normal(0.0, 0.25, size=(300, 2))
        yb = ((xb[:, 0] > 0) if i % 2 == 0 else (xb[:, 0] <= 0)).astype(int)
        blocks_x.append(xb)
        blocks_y.append(yb)
    stream = NumpyStream(np.vstack(blocks_x), np.concatenate(blocks_y))

    if detector_kind == "rddm":
        drift_det: BaseDriftDetector = RDDM()
        warn_det: BaseDriftDetector | None = None
    elif detector_kind == "dual_adwin":
        drift_det = ADWIN(delta=1e-4)
        warn_det = ADWIN(delta=1e-2)
    else:
        drift_det = _PurePythonDetector()
        warn_det = None

    drift_ev_indices: list[int] = []
    warn_ev_indices: list[int] = []
    both_ev: list[DriftOrWarningEvent] = []
    drift_det.events.subscribe(DriftEvent, lambda e: drift_ev_indices.append(e.index))
    if WarningEvent in drift_det.emits:
        drift_det.events.subscribe(
            WarningEvent, lambda e: warn_ev_indices.append(e.index)
        )
    drift_det.events.subscribe(DriftOrWarningEvent, both_ev.append)

    learner = GroCH(
        schema=stream.get_schema(),
        base_learner=HoeffdingTree(schema=stream.get_schema(), random_seed=1),
        drift_detection_method=drift_det,
        warning_detection_method=warn_det,
        min_w_size_for_drift=5,
        force_early_drifts=True,
        random_seed=1,
    )
    prequential_evaluation(stream=stream, learner=learner)

    assert learner.drift_detector is drift_det
    assert drift_det.idx == learner.n_samples_seen
    assert drift_det.detection_index == drift_ev_indices
    assert drift_det.warning_index == warn_ev_indices
    assert len(drift_det.detection_index) >= 1
    assert len(both_ev) == len(drift_ev_indices) + len(warn_ev_indices)


def test_groch_capymoa_drift_ecosystem(tmp_path):
    """GroCH integrates with DriftStream, EvaluateDriftDetector, plot_windowed_results, and ClassifierPipeline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stream = RecurrentConceptDriftStream(
        concept_list=[
            SEA(function=1, instance_random_seed=1),
            SEA(function=3, instance_random_seed=2),
        ],
        max_recurrences_per_concept=2,
        transition_type_template=AbruptDrift(position=500),
        concept_name_list=["c1", "c2"],
    )
    learner = GroCH(
        schema=stream.get_schema(),
        base_learner=HoeffdingTree(schema=stream.get_schema(), random_seed=1),
        min_insertion_threshold=50,
        min_w_size_for_drift=5,
        random_seed=1,
    )
    results = evaluate_classifier(stream, learner, max_instances=1500, window_size=250)
    assert results["drifts"]

    drift_eval = EvaluateDriftDetector(max_delay=500)
    metrics = drift_eval.calc_performance(
        trues=np.array(results["drifts"]),
        preds=np.array(learner.detection_index),
        tot_n_instances=learner.n_samples_seen,
    )
    assert np.isfinite(metrics.precision)
    assert np.isfinite(metrics.recall)
    assert np.isfinite(metrics.f1)

    plot_windowed_results(
        results, metric="accuracy", save_only=True, figure_path=str(tmp_path) + "/"
    )
    plt.close("all")

    stream2 = ElectricityTiny()
    pipe_learner = GroCH(
        schema=stream2.get_schema(),
        base_learner=HoeffdingTree(schema=stream2.get_schema(), random_seed=1),
        random_seed=1,
    )
    pipeline = (
        ClassifierPipeline()
        .add_classifier(pipe_learner)
        .add_drift_detector(ADWIN(), prediction_is_correct())
    )
    for _ in range(200):
        inst = stream2.next_instance()
        pipeline.predict(inst)
        pipeline.train(inst)


def test_groch_euclidean_concept_distance_unit():
    """_moa_euclidean_concept_distance handles nominal, constant, asymmetric, and tied points."""
    query = np.array([[0.0, 5.0, 1.0], [10.0, 5.0, 0.0]], dtype=np.float64)
    target = np.array([[0.0, 5.0, 1.0], [2.0, 5.0, 1.0]], dtype=np.float64)
    nom_mask = np.array([False, False, True], dtype=bool)
    dist = _moa_euclidean_concept_distance(
        query, target, query_nominal_mask=nom_mask, target_nominal_mask=nom_mask
    )
    assert np.isfinite(dist) and dist > 0.0

    q_tie = np.array([[1.0, 0.0]], dtype=np.float64)
    t_tie = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    assert _moa_euclidean_concept_distance(q_tie, t_tie) == pytest.approx(0.0)


def test_groch_singular_n_matrices_pinv_fallback():
    """_per_group_mahalanobis_distance falls back to pinv on constant/rank-deficient columns."""
    a = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    b = np.array([[3.0, 1.0, 1.0], [4.0, 1.0, 1.0], [5.0, 1.0, 1.0]])
    dist = _per_group_mahalanobis_distance(a, b)
    assert np.isfinite(dist) and dist > 0.0


def test_groch_params_roundtrip_and_save_load(tmp_path):
    """GroCH supports get_params()/from_params() and JPickler save_model()/load_model()."""
    stream = ElectricityTiny()
    schema = stream.get_schema()

    learner = GroCH(
        schema=schema,
        base_learner=HoeffdingTree(schema=schema, random_seed=1),
        min_insertion_threshold=20,
        min_w_size_for_drift=2,
        random_seed=1,
    )
    for _ in range(800):
        learner.train(stream.next_instance())

    groch_params = learner.get_params()
    rebuilt = GroCH.from_params(schema, groch_params, learner.random_seed)
    assert rebuilt.get_params() == groch_params

    model_path = tmp_path / "groch_model.pkl"
    with open(model_path, "wb") as f:
        save_model(learner, f)
    with open(model_path, "rb") as f:
        loaded: GroCH = load_model(f)  # type: ignore[assignment]

    for _ in range(100):
        inst = stream.next_instance()
        assert learner.predict(inst) == loaded.predict(inst)
        assert np.allclose(learner.predict_proba(inst), loaded.predict_proba(inst))
        learner.train(inst)
        loaded.train(inst)
