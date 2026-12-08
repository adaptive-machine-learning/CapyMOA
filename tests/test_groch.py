# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the pure-Python CapyMOA GroCH classifier and capymoa.cluster.GNG."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from capymoa.classifier import (
    GroCH,
    GroCHDriftEvent,
    GroCHEvent,
    GroCHEvictionEvent,
    GroCHInsertionEvent,
    GroCHRetrievalEvent,
    GroCHWarningStartEvent,
    HoeffdingTree,
    evaluate_classifier,
)
from capymoa.classifier._groch import (
    _moa_euclidean_concept_distance,
    _snapshot_classifier,
)
from capymoa.cluster import GNG
from capymoa.cluster._gng import (
    _mahalanobis_distance,
    _per_group_mahalanobis_distance,
    _safe_inv,
)
from capymoa.cluster.evaluate import ClusteringEvaluator
from capymoa.core.io import load_model, save_model
from capymoa.datasets import ElectricityTiny
from capymoa.drift.base_detector import BaseDriftDetector
from capymoa.drift.detectors import ADWIN, RDDM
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


def test_groch_gng_pure_python():
    """capymoa.cluster.GNG learns topologies, prunes aged edges, and clones cleanly."""
    gng = GNG(lambda_=5, max_age=20, max_nodes=12)
    rng = np.random.default_rng(42)
    for _ in range(40):
        center = np.array([0.0, 0.0]) if rng.random() < 0.5 else np.array([10.0, 10.0])
        gng.learn_array(center + rng.normal(0.0, 0.1, size=2))

    assert gng.implements_micro_clusters() is True
    assert gng.implements_macro_clusters() is False
    assert gng.n_clusters >= 2
    assert gng.n_prototypes_created > 0
    assert len(gng.get_micro_clustering_result().get_centers()) == gng.n_clusters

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

    # Analytical pooled-covariance Mahalanobis distance (PerGroupMahalanobisDistanceTest)
    a = np.array([[-1.0, -2.0], [1.0, -2.0], [-1.0, 2.0], [1.0, 2.0]])
    b = np.array([[2.0, 6.0], [4.0, 6.0], [2.0, 10.0], [4.0, 10.0]])
    assert _per_group_mahalanobis_distance(a, b) == pytest.approx(5.0)


def test_groch_invalid_options():
    """Invalid categorical options raise ValueError before initializing MOA objects."""
    with pytest.raises(ValueError, match="distance_metric"):
        GroCH(schema=None, distance_metric="Cosine")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="number_of_matrices"):
        GroCH(schema=None, number_of_matrices="2 Matrices")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="group_replacement_policy"):
        GroCH(schema=None, group_replacement_policy="LRU")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="priority_of_recurring_classifiers"):
        GroCH(schema=None, priority_of_recurring_classifiers="Random")  # type: ignore[arg-type]


def test_groch_default_electricity_tiny():
    """GroCH runs cleanly on ElectricityTiny, emits events, and supports Clusterer GNG."""
    stream = ElectricityTiny()
    learner = GroCH(
        schema=stream.get_schema(),
        base_learner=HoeffdingTree(schema=stream.get_schema()),
        distance_metric="Euclidean",
        console_log_level=0,
    )
    received: list[GroCHEvent] = []
    learner.events.subscribe(GroCHEvent, received.append)

    results = prequential_evaluation(
        stream=stream,
        learner=learner,
        max_instances=1000,
    )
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


@pytest.mark.parametrize("policy", ["FIFO", "Least Used Model"])
def test_groch_recurring_concept_history(policy: str):
    """GroCH populates Concept History and handles drifts under FIFO, LUFO, and n Matrices."""
    rng = np.random.default_rng(7)
    n_per_block = 300
    x1 = rng.normal(0.0, 0.3, size=(n_per_block, 2))
    y1 = (x1[:, 0] + x1[:, 1] > 0).astype(int)
    x2 = rng.normal(5.0, 0.3, size=(n_per_block, 2))
    y2 = (x2[:, 0] - x2[:, 1] < 5.0).astype(int)
    x3 = rng.normal(0.0, 0.3, size=(n_per_block, 2))
    y3 = (x3[:, 0] + x3[:, 1] > 0).astype(int)

    X = np.vstack([x1, x2, x3])
    y = np.concatenate([y1, y2, y3])
    stream = NumpyStream(X, y)

    learner = GroCH(
        schema=stream.get_schema(),
        base_learner=HoeffdingTree(schema=stream.get_schema(), random_seed=1),
        distance_metric="Mahalanobis",
        number_of_matrices="n Matrices",
        dist_threshold=2.0,
        max_group_size=2,
        min_insertion_threshold=50,
        min_w_size_for_drift=5,
        group_replacement_policy=policy,  # type: ignore[arg-type]
        console_log_level=0,
    )
    results = prequential_evaluation(stream=stream, learner=learner)
    assert results["cumulative"]["accuracy"] > 50.0
    assert learner.n_samples_seen == len(X)


def test_groch_dual_adwin_detectors():
    """GroCH supports separate warning and drift detectors (e.g. dual ADWIN)."""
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
        distance_metric="Euclidean",
        force_early_drifts=True,
        console_log_level=0,
    )
    events: list[GroCHEvent] = []
    learner.events.subscribe(GroCHEvent, events.append)
    results = prequential_evaluation(stream=stream, learner=learner)
    assert results["cumulative"]["accuracy"] > 50.0
    assert any(isinstance(e, GroCHWarningStartEvent) for e in events)


def test_groch_custom_topology_learner_and_cluster_evaluator():
    """GNG works with ClusteringEvaluator and as a pluggable topology_learner in GroCH."""
    stream = ElectricityTiny()
    schema = stream.get_schema()
    gng = GNG(schema=schema, lambda_=5, max_age=50)
    evaluator = ClusteringEvaluator(update_interval=50)
    for _ in range(100):
        gng.train(stream.next_instance())
        evaluator.update(gng)
    assert len(evaluator.get_measurements()["micro"]) == 2

    stream.restart()
    learner = GroCH(
        schema=schema,
        base_learner=HoeffdingTree(schema=schema, random_seed=1),
        topology_learner=GNG(schema=schema, lambda_=5, max_age=50),
        distance_metric="Euclidean",
        console_log_level=0,
    )
    results = prequential_evaluation(stream=stream, learner=learner, max_instances=500)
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
        distance_metric="Euclidean",
        min_insertion_threshold=10,
        min_w_size_for_drift=1,
        console_log_level=0,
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
    # State must already be updated when callbacks run
    for event, last_drift_at, det_idx, warn_idx in handler.seen:
        if isinstance(event, GroCHWarningStartEvent):
            assert warn_idx[-1] == event.instance_index
        elif isinstance(event, GroCHDriftEvent):
            assert last_drift_at == event.instance_index
            if not event.details.get("was_false_alarm", True):
                assert det_idx[-1] == event.instance_index

    # Verify causal order DRIFT -> RETRIEVAL -> INSERTION at normal drift steps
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

    # Verify EARLY_DRIFT_2 - NOT ENOUGH PROTOTYPES emission
    stream2 = ElectricityTiny()
    early_proto_learner = GroCH(
        schema=stream2.get_schema(),
        base_learner=HoeffdingTree(schema=stream2.get_schema(), random_seed=1),
        distance_metric="Euclidean",
        min_w_size_for_drift=1,
        min_topology_size_for_drift=999,
        console_log_level=0,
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
        drift_det = RDDM()
        warn_det = None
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
        distance_metric="Euclidean",
        min_w_size_for_drift=5,
        force_early_drifts=True,
        console_log_level=0,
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
        distance_metric="Euclidean",
        min_insertion_threshold=50,
        min_w_size_for_drift=5,
        console_log_level=0,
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
        distance_metric="Euclidean",
        console_log_level=0,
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
    # Asymmetric target vs query ranges + constant column + nominal column
    query = np.array([[0.0, 5.0, 1.0], [10.0, 5.0, 0.0]], dtype=np.float64)
    target = np.array([[0.0, 5.0, 1.0], [2.0, 5.0, 1.0]], dtype=np.float64)
    nom_mask = np.array([False, False, True], dtype=bool)
    dist = _moa_euclidean_concept_distance(
        query, target, query_nominal_mask=nom_mask, target_nominal_mask=nom_mask
    )
    assert np.isfinite(dist) and dist > 0.0

    # Exact tie in target space between two targets at different query-space distances
    q_tie = np.array([[1.0, 0.0]], dtype=np.float64)
    t_tie = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    # In target space (range 2): q=0.5, t0=0.0, t1=1.0 -> exact tie (0.5 vs 0.5)
    # In query space (range 0): constant column normalizes to 0.0 -> mean distance 0.0
    assert _moa_euclidean_concept_distance(q_tie, t_tie) == pytest.approx(0.0)


def test_groch_singular_n_matrices_pinv_fallback():
    """_per_group_mahalanobis_distance falls back to pinv on constant/rank-deficient columns."""
    a = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    b = np.array([[3.0, 1.0, 1.0], [4.0, 1.0, 1.0], [5.0, 1.0, 1.0]])
    dist = _per_group_mahalanobis_distance(a, b)
    assert np.isfinite(dist) and dist > 0.0


def test_groch_params_roundtrip_and_save_load(tmp_path):
    """GNG/GroCH support get_params()/from_params() and JPickler save_model()/load_model()."""
    stream = ElectricityTiny()
    schema = stream.get_schema()

    gng = GNG(schema=schema, lambda_=10, max_age=80, max_nodes=25)
    gng_params = gng.get_params()
    gng_rebuilt = GNG.from_params(schema, gng_params)
    assert gng_rebuilt.get_params() == gng_params

    for _ in range(150):
        gng.train(stream.next_instance())
    gng_path = tmp_path / "gng_model.pkl"
    with open(gng_path, "wb") as f:
        save_model(gng, f)
    with open(gng_path, "rb") as f:
        loaded_gng: GNG = load_model(f)  # type: ignore[assignment]
    for _ in range(100):
        inst = stream.next_instance()
        gng.train(inst)
        loaded_gng.train(inst)
    assert np.allclose(gng.prototypes_array, loaded_gng.prototypes_array)
    stream.restart()

    learner = GroCH(
        schema=schema,
        base_learner=HoeffdingTree(schema=schema, random_seed=1),
        distance_metric="Euclidean",
        min_insertion_threshold=20,
        min_w_size_for_drift=5,
        console_log_level=0,
    )
    for _ in range(400):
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
