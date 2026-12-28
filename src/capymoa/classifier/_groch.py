"""Growing Concept History (GroCH) classifier for recurring concept drift.

Author and developer: Andrés L. Suárez-Cetrulo.
"""

from __future__ import annotations

import collections
import copy
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from capymoa.base import Classifier, Clusterer, MOAClassifier, MOAClusterer
from capymoa.core import (
    Instance,
    LabeledInstance,
    LabelIndex,
    LabelProbabilities,
)
from capymoa.drift.base_detector import BaseDriftDetector, MOADriftDetector
from capymoa.drift.detectors import RDDM
from capymoa.drift.events import WarningEvent
from capymoa.events import Dispatcher
from capymoa.stream import Schema

from ._groch_gng import _GNG, _per_group_mahalanobis_distance, _safe_inv
from .events import (
    GroCHDriftEvent,
    GroCHEvictionEvent,
    GroCHInsertionEvent,
    GroCHRetrievalEvent,
    GroCHWarningStartEvent,
)

__all__ = ["GroCH"]

logger = logging.getLogger(__name__)

_DISTANCE_METRICS = ("Euclidean", "Mahalanobis")
_MATRIX_MODES = ("1 matrix only", "n Matrices")
_REPLACEMENT_POLICIES = ("FIFO", "Least Used Model")
_RECURRING_PRIORITIES = ("Old", "New")
_WARNINGLESS_MOA_DETECTORS = (
    "ADWINChangeDetector",
    "CusumDM",
    "GeometricMovingAverageDM",
    "PageHinkleyDM",
    "SEEDChangeDetector",
)


def _detector_has_warning_zone(detector: BaseDriftDetector) -> bool:
    """Return False for detectors that signal changes directly without a warning zone."""
    if WarningEvent not in detector.emits:
        return False
    if isinstance(detector, MOADriftDetector):
        java_cls_name = type(detector.moa_detector).__name__
        if java_cls_name.endswith(_WARNINGLESS_MOA_DETECTORS):
            return False
    return True


def _clone_detector(detector: BaseDriftDetector) -> BaseDriftDetector:
    """Clone a live drift detector without calling ``copy.deepcopy`` on MOA objects."""
    if isinstance(detector, MOADriftDetector):
        cloned_java = detector.moa_detector.copy()
        new_det = type(detector).from_params(params=detector.get_params())
        new_det.moa_detector = cloned_java
        new_det.in_concept_change = detector.in_concept_change
        new_det.in_warning_zone = detector.in_warning_zone
        new_det.detection_index = list(detector.detection_index)
        new_det.warning_index = list(detector.warning_index)
        new_det.data = list(detector.data)
        new_det.idx = detector.idx
        return new_det
    return copy.deepcopy(detector)


def _moa_euclidean_concept_distance(
    query: np.ndarray,
    target: np.ndarray,
    query_nominal_mask: np.ndarray | None = None,
    target_nominal_mask: np.ndarray | None = None,
) -> float:
    """Compute MOA's EuclideanConceptDistance with NormalizableDistance range scaling."""
    q = np.asarray(query, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if (
        q.ndim != 2
        or t.ndim != 2
        or len(q) == 0
        or len(t) == 0
        or q.shape[1] != t.shape[1]
    ):
        return float("inf")

    d = q.shape[1]
    q_nom = (
        np.asarray(query_nominal_mask, dtype=bool)
        if query_nominal_mask is not None and len(query_nominal_mask) == d
        else np.zeros(d, dtype=bool)
    )
    t_nom = (
        np.asarray(target_nominal_mask, dtype=bool)
        if target_nominal_mask is not None and len(target_nominal_mask) == d
        else np.zeros(d, dtype=bool)
    )

    def _prep(
        mat: np.ndarray, ref: np.ndarray, nom: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        num_idx = ~nom
        if np.any(num_idx):
            ref_num = ref[:, num_idx]
            r_min = np.min(ref_num, axis=0)
            r_max = np.max(ref_num, axis=0)
            r_width = r_max - r_min
            mat_num = mat[:, num_idx]
            norm_num = np.zeros_like(mat_num, dtype=np.float64)
            np.divide(mat_num - r_min, r_width, out=norm_num, where=r_width > 0.0)
        else:
            norm_num = np.zeros((len(mat), 0), dtype=np.float64)
        nom_int = (
            np.trunc(mat[:, nom]).astype(np.int64)
            if np.any(nom)
            else np.zeros((len(mat), 0), dtype=np.int64)
        )
        return norm_num, nom_int

    # Pass 1: Nearest-neighbor lookup in target space (LinearNNSearchModified(target))
    q_t_num, q_t_nom = _prep(q, t, t_nom)
    t_t_num, t_t_nom = _prep(t, t, t_nom)

    # Pass 2: Distance evaluation in query space (EuclideanDistanceModified(query))
    q_q_num, q_q_nom = _prep(q, q, q_nom)
    t_q_num, t_q_nom = _prep(t, q, q_nom)

    per_query_dists = np.empty(len(q), dtype=np.float64)
    chunk_sz = 512
    for start in range(0, len(q), chunk_sz):
        end = min(start + chunk_sz, len(q))
        dsq_t = np.zeros((end - start, len(t)), dtype=np.float64)
        if q_t_num.shape[1] > 0:
            diff_t = q_t_num[start:end, None, :] - t_t_num[None, :, :]
            dsq_t += np.sum(diff_t * diff_t, axis=2)
        if q_t_nom.shape[1] > 0:
            dsq_t += np.sum(q_t_nom[start:end, None, :] != t_t_nom[None, :, :], axis=2)

        min_sq = np.min(dsq_t, axis=1)
        tie_mask = dsq_t == min_sq[:, None]
        tie_counts = np.sum(tie_mask, axis=1)

        unique_local = np.flatnonzero(tie_counts == 1)
        if len(unique_local) > 0:
            j_idx = np.argmax(tie_mask[unique_local], axis=1)
            q_idx = start + unique_local
            dsq_q = np.zeros(len(unique_local), dtype=np.float64)
            if q_q_num.shape[1] > 0:
                diff_q = q_q_num[q_idx] - t_q_num[j_idx]
                dsq_q += np.sum(diff_q * diff_q, axis=1)
            if q_q_nom.shape[1] > 0:
                dsq_q += np.sum(q_q_nom[q_idx] != t_q_nom[j_idx], axis=1)
            per_query_dists[q_idx] = np.sqrt(np.maximum(dsq_q, 0.0))

        tied_local = np.flatnonzero(tie_counts > 1)
        for li in tied_local:
            qi = start + int(li)
            js = np.flatnonzero(tie_mask[li])
            dsq_q = np.zeros(len(js), dtype=np.float64)
            if q_q_num.shape[1] > 0:
                diff_q = q_q_num[qi : qi + 1] - t_q_num[js]
                dsq_q += np.sum(diff_q * diff_q, axis=1)
            if q_q_nom.shape[1] > 0:
                dsq_q += np.sum(q_q_nom[qi : qi + 1] != t_q_nom[js], axis=1)
            per_query_dists[qi] = float(np.mean(np.sqrt(np.maximum(dsq_q, 0.0))))

    return float(np.mean(per_query_dists))


def _snapshot_classifier(learner: Classifier) -> Classifier:
    """Clone a trained classifier without using ``copy.deepcopy`` on MOA/JPype objects."""
    if isinstance(learner, MOAClassifier):
        try:
            cloned_java = learner.moa_learner.copy()
        except Exception as exc:
            raise TypeError(
                f"Cannot snapshot classifier of type {type(learner).__name__!r}: {exc}"
            ) from exc
        cls = type(learner)
        inst = cls.__new__(cls)
        Classifier.__init__(
            inst, schema=learner.schema, random_seed=learner.random_seed
        )
        inst.CLI = getattr(learner, "CLI", None)
        inst.moa_learner = cloned_java
        return inst
    if hasattr(learner, "clone") and callable(learner.clone):
        cloned = learner.clone()
        if not isinstance(cloned, Classifier):
            raise TypeError(
                f"{type(learner).__name__}.clone() must return a Classifier, "
                f"got {type(cloned).__name__!r}."
            )
        return cloned
    if isinstance(learner, Classifier):
        memo: dict[int, Any] = {}
        schema_obj = getattr(learner, "schema", None)
        if schema_obj is not None:
            memo[id(schema_obj)] = schema_obj
        try:
            return copy.deepcopy(learner, memo=memo)
        except Exception as exc:
            raise TypeError(
                f"Cannot snapshot classifier of type {type(learner).__name__!r}: {exc}"
            ) from exc
    raise TypeError(
        f"Cannot snapshot classifier of type {type(learner).__name__!r}: "
        "expected a capymoa.base.Classifier."
    )


def _fresh_classifier(
    template: Classifier | Callable[[], Classifier], schema: Schema
) -> Classifier:
    """Create a fresh, untrained classifier from a template or factory."""
    if callable(template) and not isinstance(template, Classifier):
        created = template()
        if not isinstance(created, Classifier):
            raise TypeError(
                "base_learner factory must return a capymoa.base.Classifier instance, "
                f"got {type(created).__name__!r}."
            )
        return created
    if isinstance(template, MOAClassifier):
        cloned_java = template.moa_learner.copy()
        cloned_java.resetLearning()
        if schema is not None:
            cloned_java.setModelContext(schema.get_moa_header())
        cls = type(template)
        inst = cls.__new__(cls)
        Classifier.__init__(inst, schema=schema, random_seed=template.random_seed)
        inst.CLI = getattr(template, "CLI", None)
        inst.moa_learner = cloned_java
        return inst
    if hasattr(template, "clone") and callable(template.clone):
        cloned = template.clone()
        if not isinstance(cloned, Classifier):
            raise TypeError(
                f"{type(template).__name__}.clone() must return a Classifier, "
                f"got {type(cloned).__name__!r}."
            )
        return cloned
    if isinstance(template, Classifier):
        if hasattr(template, "get_params") and hasattr(type(template), "from_params"):
            try:
                return type(template).from_params(
                    schema,
                    template.get_params(),
                    getattr(template, "random_seed", None),
                )
            except (TypeError, ValueError):
                return _snapshot_classifier(template)
        return _snapshot_classifier(template)
    raise TypeError(
        f"Cannot create fresh classifier from {type(template).__name__!r}: "
        "expected a capymoa.base.Classifier or a callable factory returning one."
    )


def _capture_detector_java_template(detector: BaseDriftDetector) -> Any | None:
    """Capture an untrained Java ChangeDetector template for MOA detectors."""
    if isinstance(detector, MOADriftDetector):
        cloned_java = detector.moa_detector.copy()
        cloned_java.prepareForUse()
        cloned_java.resetLearning()
        return cloned_java
    if isinstance(detector, BaseDriftDetector):
        return None
    raise TypeError(
        f"Expected a BaseDriftDetector instance, got {type(detector).__name__!r}."
    )


def _reset_detector_state(
    detector: BaseDriftDetector,
    java_template: Any | None,
    *,
    clean_history: bool = False,
) -> None:
    """Reset detector statistics while preserving CapyMOA event subscriptions and history."""
    if isinstance(detector, MOADriftDetector) and java_template is not None:
        cloned_java = java_template.copy()
        cloned_java.prepareForUse()
        cloned_java.resetLearning()
        detector.moa_detector = cloned_java
        detector.in_concept_change = False
        detector.in_warning_zone = False
        if clean_history:
            detector.detection_index = []
            detector.warning_index = []
            detector.data = []
            detector.idx = 0
        return
    detector.reset(clean_history=clean_history)


def _snapshot_clusterer(clusterer: _GNG | Clusterer) -> _GNG | Clusterer:
    """Clone a trained topology learner without using ``copy.deepcopy`` on MOA objects."""
    if isinstance(clusterer, _GNG):
        return clusterer.clone()
    if isinstance(clusterer, MOAClusterer):
        cloned_java = clusterer.moa_learner.copy()
        cls = type(clusterer)
        inst = cls.__new__(cls)
        Clusterer.__init__(
            inst, schema=clusterer.schema, random_seed=clusterer.random_seed
        )
        inst.CLI = getattr(clusterer, "CLI", None)
        inst.moa_learner = cloned_java
        return inst
    if hasattr(clusterer, "clone") and callable(clusterer.clone):
        return clusterer.clone()
    if isinstance(clusterer, Clusterer):
        memo: dict[int, Any] = {}
        schema_obj = getattr(clusterer, "schema", None)
        if schema_obj is not None:
            memo[id(schema_obj)] = schema_obj
        return copy.deepcopy(clusterer, memo=memo)
    raise TypeError(
        f"Cannot snapshot clusterer of type {type(clusterer).__name__!r}: "
        "expected a capymoa.base.Clusterer."
    )


def _fresh_clusterer(template: Clusterer, schema: Schema | None) -> Clusterer:
    """Create a fresh, untrained clusterer from a CapyMOA ``Clusterer`` template."""
    if isinstance(template, MOAClusterer):
        cloned_java = template.moa_learner.copy()
        cloned_java.resetLearning()
        if schema is not None:
            cloned_java.setModelContext(schema.get_moa_header())
        cls = type(template)
        inst = cls.__new__(cls)
        Clusterer.__init__(inst, schema=schema, random_seed=template.random_seed)
        inst.CLI = getattr(template, "CLI", None)
        inst.moa_learner = cloned_java
        return inst
    if hasattr(template, "clone") and callable(template.clone):
        return template.clone()
    if isinstance(template, Clusterer):
        if hasattr(template, "get_params") and hasattr(type(template), "from_params"):
            return type(template).from_params(
                schema,
                template.get_params(),
                getattr(template, "random_seed", None),
            )
        return _snapshot_clusterer(template)  # type: ignore[return-value]
    raise TypeError(
        f"Cannot clone clusterer of type {type(template).__name__!r}: "
        "expected a capymoa.base.Clusterer."
    )


class _TopologyDistillator:
    """Wraps internal ``_GNG`` (or a custom ``Clusterer``) to summarize stream concepts."""

    def __init__(
        self,
        clusterer: _GNG | Clusterer,
        schema: Schema | None = None,
        feature_subset: Sequence[int] | None = None,
        include_target: bool = False,
        train_online: bool = True,
        max_buffer_size: int | None = 2000,
    ) -> None:
        self.clusterer = clusterer
        self.schema = schema
        self.feature_subset = (
            list(feature_subset) if feature_subset is not None else None
        )
        self.include_target = include_target
        self.train_online = train_online
        self.max_buffer_size = max_buffer_size
        self._buffer: list[np.ndarray] = []
        self._prototypes_at_last_explicit_flush: int = 0

    def _to_pattern(self, x: np.ndarray, y_index: int | None = None) -> np.ndarray:
        vec = np.asarray(x, dtype=np.float64)
        if self.feature_subset is not None:
            vec = vec[self.feature_subset]
        if self.include_target:
            target_val = float(y_index) if y_index is not None else 0.0
            vec = np.append(vec, target_val)
        return vec

    def _train_pattern(self, pattern: np.ndarray) -> None:
        if isinstance(self.clusterer, _GNG):
            self.clusterer.learn_array(pattern)
        else:
            if self.schema is None:
                raise ValueError(
                    "Schema is required when using a generic Clusterer topology_learner."
                )
            self.clusterer.train(Instance.from_array(self.schema, pattern))

    def learn_vector(self, x: np.ndarray, y_index: int | None = None) -> None:
        pattern = self._to_pattern(x, y_index)
        if not np.all(np.isfinite(pattern)):
            return
        if self.train_online:
            self._train_pattern(pattern)
        else:
            self._buffer.append(pattern)
            if (
                self.max_buffer_size is not None
                and len(self._buffer) >= self.max_buffer_size
            ):
                self.train_from_buffer(explicit=False)

    def train_from_buffer(self, *, explicit: bool = True) -> None:
        if self._buffer:
            for pattern in self._buffer:
                self._train_pattern(pattern)
            self._buffer.clear()
        if explicit and isinstance(self.clusterer, _GNG):
            self._prototypes_at_last_explicit_flush = int(
                self.clusterer.n_prototypes_created
            )

    @property
    def n_prototypes_created(self) -> int:
        self.train_from_buffer()
        if isinstance(self.clusterer, _GNG):
            return int(self.clusterer.n_prototypes_created)
        return len(self.prototypes_array)

    @property
    def n_prototypes_created_unflushed(self) -> int:
        """Prototype count as of the last explicit flush (as MOA's buffered GNG reports it)."""
        if not self.train_online and isinstance(self.clusterer, _GNG):
            return self._prototypes_at_last_explicit_flush
        if isinstance(self.clusterer, _GNG):
            return int(self.clusterer.n_prototypes_created)
        return self.n_prototypes_created

    @property
    def prototypes_array(self) -> np.ndarray:
        self.train_from_buffer()
        if isinstance(self.clusterer, _GNG):
            return self.clusterer.prototypes_array
        if self.clusterer.implements_micro_clusters():
            centers = self.clusterer.get_micro_clustering_result().get_centers()
        else:
            centers = self.clusterer.get_clustering_result().get_centers()
        if not centers:
            return np.zeros((0, 0), dtype=np.float64)
        return np.asarray(centers, dtype=np.float64)

    def clone(self) -> _TopologyDistillator:
        cloned = _TopologyDistillator(
            clusterer=_snapshot_clusterer(self.clusterer),
            schema=self.schema,
            feature_subset=self.feature_subset,
            include_target=self.include_target,
            train_online=self.train_online,
            max_buffer_size=self.max_buffer_size,
        )
        cloned._buffer = [b.copy() for b in self._buffer]
        cloned._prototypes_at_last_explicit_flush = (
            self._prototypes_at_last_explicit_flush
        )
        return cloned

    def __deepcopy__(self, memo: dict[int, Any]) -> _TopologyDistillator:
        cloned = self.clone()
        memo[id(self)] = cloned
        return cloned


class _LocalLearner:
    """Wraps a CapyMOA Classifier with Concept History lifecycle metadata."""

    def __init__(self, model: Classifier, created_at: int = 0) -> None:
        self.model = model
        self.usage: int = 0
        self.created_at: int = created_at
        self.last_time_used: float = float(created_at)
        self.instances_trained: int = 0
        self.cum_evaluated: int = 0
        self.cum_correct: int = 0
        self._w_results: collections.deque[int] | None = None

    def predict(self, instance: Instance) -> LabelIndex:
        return self.model.predict(instance)

    def predict_proba(self, instance: Instance) -> LabelProbabilities:
        return self.model.predict_proba(instance)

    def train(self, instance: LabeledInstance) -> None:
        self.instances_trained += 1
        self.model.train(instance)

    def clone(self) -> _LocalLearner:
        cloned = _LocalLearner(_snapshot_classifier(self.model), self.created_at)
        cloned.usage = self.usage
        cloned.last_time_used = self.last_time_used
        cloned.instances_trained = self.instances_trained
        cloned.cum_evaluated = self.cum_evaluated
        cloned.cum_correct = self.cum_correct
        if self._w_results is not None:
            cloned._w_results = collections.deque(
                self._w_results, maxlen=self._w_results.maxlen
            )
        return cloned

    def __deepcopy__(self, memo: dict[int, Any]) -> _LocalLearner:
        cloned = self.clone()
        memo[id(self)] = cloned
        return cloned


class GroCH(Classifier):
    """Growing Concept History (GroCH) meta-classifier for recurring concepts.

    Growing Concept History (GroCH) [#0]_ maintains an active foreground
    classifier, a background classifier trained during drift warnings, and a
    topology-indexed Concept History (CH) using Growing Neural Gas (GNG)
    summaries of past concepts. When concept drift is detected, GroCH compares
    the current concept's topology against stored groups using Euclidean or
    Mahalanobis distance and reactivates the best matching historical classifier
    when a recurring concept is identified.

    Concept History lifecycle events (defined in :mod:`capymoa.classifier.events`)
    are emitted via ``self.events`` (:class:`~capymoa.events.Dispatcher`).

    Author and developer: Andrés L. Suárez-Cetrulo.

    >>> from capymoa.classifier import GroCH, evaluate_classifier
    >>> from capymoa.datasets import ElectricityTiny
    >>>
    >>> stream = ElectricityTiny()
    >>> classifier = GroCH(
    ...     schema=stream.get_schema(),
    ...     min_w_size_for_drift=2,
    ...     min_insertion_threshold=50,
    ...     random_seed=1,
    ... )
    >>> results = evaluate_classifier(stream, classifier)
    >>> print(f"{results['cumulative']['accuracy']:.2f}")
    89.25
    >>> classifier.detection_index
    [182, 454, 907, 1590, 1795, 1984]
    >>> classifier.recurring_drift_index
    [1590, 1984]

    .. [#0] `Suárez-Cetrulo, A. L., Cervantes, A., & Quintana, D. (2026).
             A growing concept history of recurring classifiers for high-frequency
             data streams. Neurocomputing, 684, 133506.
             <https://doi.org/10.1016/j.neucom.2026.133506>`_
    """

    emits = (
        GroCHWarningStartEvent,
        GroCHDriftEvent,
        GroCHRetrievalEvent,
        GroCHInsertionEvent,
        GroCHEvictionEvent,
    )

    def __init__(
        self,
        schema: Schema,
        random_seed: int | None = None,
        base_learner: Classifier | Callable[[], Classifier] | None = None,
        drift_detection_method: BaseDriftDetector | None = None,
        warning_detection_method: BaseDriftDetector | None = None,
        distance_metric: Literal["Euclidean", "Mahalanobis"] = "Euclidean",
        number_of_matrices: Literal["1 matrix only", "n Matrices"] = "1 matrix only",
        inv_cov: np.ndarray | None = None,
        dist_threshold: float = 1.0,
        max_group_size: int = 1,
        default_window: int = 500,
        min_insertion_threshold: int = 200,
        min_w_size_for_drift: int = 10,
        beta_penalty: float = 0.5,
        gng_lambda: int = 5,
        gng_max_age: int = 200,
        gng_max_nodes: int | None = 300,
        gng_eps_b: float = 0.2,
        gng_eps_n: float = 0.006,
        gng_alpha: float = 0.5,
        gng_d: float = 0.995,
        max_topology_buffer: int | None = 2000,
        evaluator_width: int | None = None,
        group_replacement_policy: Literal["FIFO", "Least Used Model"] = "FIFO",
        priority_of_recurring_classifiers: Literal["Old", "New"] = "New",
        min_topology_size_for_drift: int = 1,
        always_insert: bool = False,
        force_early_drifts: bool = False,
        insert_on_early_drift: bool = False,
        always_reset_warning_at_early_drift: bool = False,
        save_classifiers_on_false_alarm: bool = False,
        train_on_warn: bool = True,
        train_active_on_warn: bool | None = None,
        train_after_drift_evaluation: bool = False,
        train_recurring_on_w: bool = True,
        weighted_tests_on_warn: bool = False,
        test_with_bkg_on_warn: bool = False,
        end_of_warning_after_warning_zone: bool = False,
        active_better_when_bkg_nan: bool = False,
        update_group_topologies: bool = False,
        multi_cluster: bool = False,
        feature_subset: Sequence[int] | None = None,
        include_target_in_topology: bool = True,
        train_topology_online: bool = False,
        topology_learner: Clusterer | None = None,
        pre_training_data: Sequence[tuple[Sequence[LabeledInstance], Classifier | None]]
        | None = None,
        gng_dist_metric: Literal["Euclidean", "Mahalanobis"] | None = None,
        console_log_level: int = 0,
    ) -> None:
        """Initialize the GroCH meta-classifier.

        :param schema: Classification schema describing stream attributes and classes.
        :param random_seed: Seed for random choices. ``None`` draws a fresh seed from
            NumPy's global random generator.
        :param base_learner: Base CapyMOA ``Classifier`` instance or zero-argument
            factory callable returning one. Defaults to ``HoeffdingTree``.
        :param drift_detection_method: Primary drift detector. Defaults to ``RDDM()``.
        :param warning_detection_method: Optional warning detector. When ``None``, shares
            ``drift_detection_method`` if it emits warnings, or pairs an
            ``ADWIN(delta=0.01)`` warning detector when ``drift_detection_method`` has
            no warning zone.
        :param distance_metric: Concept similarity metric (``"Euclidean"`` or
            ``"Mahalanobis"``). Defaults to ``"Euclidean"``. When ``"Mahalanobis"`` is
            selected with ``"1 matrix only"``, either ``inv_cov`` or ``pre_training_data``
            must be provided.
        :param number_of_matrices: Mahalanobis covariance mode (``"1 matrix only"`` for a
            single global precision matrix, or ``"n Matrices"`` for per-group pooled
            covariance).
        :param inv_cov: Optional pre-computed precision matrix (inverse covariance) for
            Mahalanobis distance.
        :param dist_threshold: Maximum prototype-to-group distance threshold (``sigma``).
        :param max_group_size: Maximum number of stored classifiers per group (``omega``).
        :param default_window: Maximum warning window size before reset (``mu``).
        :param min_insertion_threshold: Minimum trained instances required before inserting
            the active classifier into the Concept History (``beta_stability``).
        :param min_w_size_for_drift: Minimum warning window length for a normal drift
            (``theta``).
        :param beta_penalty: Multiplicative weight factor for weighted warning tests.
        :param gng_lambda: GNG node insertion interval (must be ``>= 1``).
        :param gng_max_age: GNG maximum edge age before pruning (must be ``>= 1``).
        :param gng_max_nodes: Maximum number of GNG prototype units per concept
            (defaults to ``300``; pass ``None`` for uncapped duration-dependent
            prototype growth as in the original paper).
        :param gng_eps_b: GNG learning rate for the winning unit.
        :param gng_eps_n: GNG learning rate for topological neighbors of the winner.
        :param gng_alpha: GNG error reduction factor on unit insertion.
        :param gng_d: GNG global per-step error decay factor.
        :param max_topology_buffer: Chunk size for flushing buffered pre-drift vectors
            into the topology learner when ``train_topology_online=False`` (defaults to
            ``2000``; ``None`` buffers until drift).
        :param evaluator_width: Optional maximum length of the per-learner evaluation
            window during warnings. ``None`` keeps every result of the warning window.
        :param group_replacement_policy: Group eviction policy (``"FIFO"`` or
            ``"Least Used Model"``).
        :param priority_of_recurring_classifiers: Tie-breaking order among equal-error
            historical classifiers (``"Old"`` or ``"New"``).
        :param min_topology_size_for_drift: Minimum number of created prototypes required
            before inserting into the Concept History.
        :param always_insert: If ``True``, always insert into the matched group even
            without error improvement.
        :param force_early_drifts: If ``True``, evaluate active vs. background transitions
            even when the warning window is shorter than ``min_w_size_for_drift``.
        :param insert_on_early_drift: If ``True``, allow Concept History insertion on
            early drifts.
        :param always_reset_warning_at_early_drift: If ``True``, reset the warning window
            before background training on early drifts.
        :param save_classifiers_on_false_alarm: If ``True``, save the warning-onset
            snapshot into the Concept History on false alarms.
        :param train_on_warn: If ``True``, train the background classifier during warnings.
        :param train_active_on_warn: If ``True``, continue training the active classifier
            during warnings; defaults to ``train_on_warn``.
        :param train_after_drift_evaluation: If ``True``, train learners and update
            topology after drift detection rather than before.
        :param train_recurring_on_w: If ``True``, replay warning window instances onto a
            reactivated historical classifier.
        :param weighted_tests_on_warn: If ``True``, switch warning predictions to the
            background classifier when its weight exceeds the active classifier's weight.
        :param test_with_bkg_on_warn: If ``True``, predict with the background classifier
            once the warning window reaches ``min_w_size_for_drift``.
        :param end_of_warning_after_warning_zone: If ``True``, reset the warning window
            when exiting the warning zone.
        :param active_better_when_bkg_nan: If ``True``, prefer the active classifier
            (using cumulative accuracy fallback) when the background window error is NaN.
        :param update_group_topologies: If ``True``, update the matched group's stored
            topology upon insertion.
        :param multi_cluster: If ``True``, evaluate classifiers across all groups within
            ``dist_threshold``.
        :param feature_subset: Optional sequence of feature indices for topology learning.
        :param include_target_in_topology: If ``True`` (default), append ``y_index`` to
            topology vectors.
        :param train_topology_online: If ``True``, update GNG on each sample; if ``False``
            (default), buffer pre-drift samples and flush in chunks of
            ``max_topology_buffer`` (and on drift).
        :param topology_learner: Optional CapyMOA ``Clusterer`` template overriding the
            internal GNG topology learner.
        :param pre_training_data: Optional sequence of ``(instances, base_model)`` pairs
            used to pre-populate the Concept History and estimate global covariance.
        :param gng_dist_metric: Optional distance metric override for internal GNG updates
            (``"Euclidean"`` or ``"Mahalanobis"``).
        :param console_log_level: Logging verbosity emitted through ``logging``
            (``0`` for silent, ``1`` for info, ``>= 2`` for debug).
        """
        if (
            schema is None
            or not isinstance(schema, Schema)
            or not schema.is_classification()
        ):
            raise ValueError(
                "GroCH requires a classification Schema (`schema.is_classification()` must be True)."
            )
        if distance_metric not in _DISTANCE_METRICS:
            raise ValueError(
                f"Invalid distance_metric={distance_metric!r}; expected one of {_DISTANCE_METRICS}."
            )
        if number_of_matrices not in _MATRIX_MODES:
            raise ValueError(
                f"Invalid number_of_matrices={number_of_matrices!r}; expected one of {_MATRIX_MODES}."
            )
        if group_replacement_policy not in _REPLACEMENT_POLICIES:
            raise ValueError(
                f"Invalid group_replacement_policy={group_replacement_policy!r}; "
                f"expected one of {_REPLACEMENT_POLICIES}."
            )
        if priority_of_recurring_classifiers not in _RECURRING_PRIORITIES:
            raise ValueError(
                f"Invalid priority_of_recurring_classifiers={priority_of_recurring_classifiers!r}; "
                f"expected one of {_RECURRING_PRIORITIES}."
            )
        if gng_dist_metric is not None and gng_dist_metric not in _DISTANCE_METRICS:
            raise ValueError(
                f"Invalid gng_dist_metric={gng_dist_metric!r}; expected one of {_DISTANCE_METRICS}."
            )

        if dist_threshold < 0.0:
            raise ValueError(f"dist_threshold must be >= 0, got {dist_threshold}.")
        if max_group_size < 1:
            raise ValueError(f"max_group_size must be >= 1, got {max_group_size}.")
        if default_window < 1:
            raise ValueError(f"default_window must be >= 1, got {default_window}.")
        if min_insertion_threshold < 0:
            raise ValueError(
                f"min_insertion_threshold must be >= 0, got {min_insertion_threshold}."
            )
        if min_w_size_for_drift < 1:
            raise ValueError(
                f"min_w_size_for_drift must be >= 1, got {min_w_size_for_drift}."
            )
        if beta_penalty <= 0.0:
            raise ValueError(f"beta_penalty must be > 0, got {beta_penalty}.")
        if gng_lambda < 1:
            raise ValueError(f"gng_lambda must be >= 1, got {gng_lambda}.")
        if gng_max_age < 1:
            raise ValueError(f"gng_max_age must be >= 1, got {gng_max_age}.")
        if gng_max_nodes is not None and gng_max_nodes < 2:
            raise ValueError(
                f"gng_max_nodes must be >= 2 or None, got {gng_max_nodes}."
            )
        if max_topology_buffer is not None and max_topology_buffer < 2:
            raise ValueError(
                f"max_topology_buffer must be >= 2 or None, got {max_topology_buffer}."
            )
        if min_topology_size_for_drift < 1:
            raise ValueError(
                f"min_topology_size_for_drift must be >= 1, got {min_topology_size_for_drift}."
            )
        if evaluator_width is not None and evaluator_width < 1:
            raise ValueError(
                f"evaluator_width must be >= 1 or None, got {evaluator_width}."
            )

        n_attrs = schema.get_num_attributes()
        if feature_subset is not None:
            feat_list: list[int] | None = [int(idx) for idx in feature_subset]
            if not feat_list or any(idx < 0 or idx >= n_attrs for idx in feat_list):
                raise ValueError(
                    f"feature_subset must be a non-empty sequence of indices in [0, {n_attrs - 1}]."
                )
        else:
            feat_list = None

        topo_dim = (len(feat_list) if feat_list is not None else n_attrs) + (
            1 if include_target_in_topology else 0
        )
        if inv_cov is not None:
            inv_cov_arr: np.ndarray | None = np.asarray(
                inv_cov, dtype=np.float64
            ).copy()
            if (
                inv_cov_arr.ndim != 2
                or inv_cov_arr.shape != (topo_dim, topo_dim)
                or not np.all(np.isfinite(inv_cov_arr))
            ):
                raise ValueError(
                    f"inv_cov must be a finite 2D array of shape ({topo_dim}, {topo_dim}), "
                    f"got shape {inv_cov_arr.shape}."
                )
        else:
            inv_cov_arr = None

        if (
            distance_metric == "Mahalanobis"
            and number_of_matrices == "1 matrix only"
            and inv_cov_arr is None
            and not pre_training_data
        ):
            raise ValueError(
                "distance_metric='Mahalanobis' with number_of_matrices='1 matrix only' "
                "requires `inv_cov` or `pre_training_data`, or set "
                "number_of_matrices='n Matrices'."
            )

        if drift_detection_method is not None and not isinstance(
            drift_detection_method, BaseDriftDetector
        ):
            raise TypeError(
                "drift_detection_method must be a BaseDriftDetector instance, "
                f"got {type(drift_detection_method).__name__!r}."
            )
        if warning_detection_method is not None and not isinstance(
            warning_detection_method, BaseDriftDetector
        ):
            raise TypeError(
                "warning_detection_method must be a BaseDriftDetector instance, "
                f"got {type(warning_detection_method).__name__!r}."
            )
        if topology_learner is not None and not isinstance(topology_learner, Clusterer):
            raise TypeError(
                "topology_learner must be a capymoa.base.Clusterer instance, "
                f"got {type(topology_learner).__name__!r}."
            )

        super().__init__(schema=schema, random_seed=random_seed)

        if base_learner is None:
            from capymoa.classifier._hoeffding_tree import HoeffdingTree

            resolved_learner: Classifier | Callable[[], Classifier] = HoeffdingTree(
                schema=schema, random_seed=self.random_seed
            )
        else:
            resolved_learner = base_learner

        # Keep an untrained template so user-supplied instances are never mutated
        if callable(resolved_learner) and not isinstance(resolved_learner, Classifier):
            self._learner_template: Classifier | Callable[[], Classifier] = (
                resolved_learner
            )
        else:
            self._learner_template = _fresh_classifier(resolved_learner, schema)

        self.drift_detector = (
            drift_detection_method if drift_detection_method is not None else RDDM()
        )
        self.warning_detector = warning_detection_method
        self.distance_metric = distance_metric
        self.number_of_matrices = number_of_matrices
        self.events = Dispatcher(emits=self.emits)
        self.sigma = dist_threshold
        self.omega = max_group_size
        self.mu = default_window
        self.beta_stability = min_insertion_threshold
        self.theta = min_w_size_for_drift
        self.beta_penalty = beta_penalty
        self.gng_lambda = gng_lambda
        self.gng_max_age = gng_max_age
        self.gng_max_nodes = gng_max_nodes
        self.gng_eps_b = gng_eps_b
        self.gng_eps_n = gng_eps_n
        self.gng_alpha = gng_alpha
        self.gng_d = gng_d
        self.max_topology_buffer = max_topology_buffer
        self.group_replacement_policy = group_replacement_policy
        self.priority_of_recurring = priority_of_recurring_classifiers
        self.min_topology_size_for_drift = min_topology_size_for_drift
        self.always_insert = always_insert
        self.force_early_drifts = force_early_drifts
        self.insert_on_early_drift = insert_on_early_drift
        self.always_reset_warning_at_early_drift = always_reset_warning_at_early_drift
        self.save_classifiers_on_false_alarm = save_classifiers_on_false_alarm
        self.train_on_warn = train_on_warn
        self._train_active_on_warn = (
            train_active_on_warn if train_active_on_warn is not None else train_on_warn
        )
        self.train_after_drift_evaluation = train_after_drift_evaluation
        self.train_recurring_on_w = train_recurring_on_w
        self.weighted_tests_on_warn = weighted_tests_on_warn
        self.test_with_bkg_on_warn = test_with_bkg_on_warn
        self.end_of_warning_after_warning_zone = end_of_warning_after_warning_zone
        self.active_better_when_bkg_nan = active_better_when_bkg_nan
        self.update_group_topologies = update_group_topologies
        self.multi_cluster = multi_cluster
        self.feature_subset = feat_list
        self.include_target_in_topology = include_target_in_topology
        self.train_topology_online = train_topology_online
        self._topology_template: Clusterer | None = (
            _fresh_clusterer(topology_learner, schema)
            if topology_learner is not None
            else None
        )
        if gng_dist_metric is not None:
            self.gng_dist_metric = gng_dist_metric
        elif number_of_matrices == "1 matrix only" and (
            inv_cov_arr is not None or bool(pre_training_data)
        ):
            self.gng_dist_metric = "Mahalanobis"
        else:
            self.gng_dist_metric = "Euclidean"
        self.console_log_level = console_log_level

        self._evaluator_width: int | None = evaluator_width

        header = schema.get_moa_header()
        feat_indices = (
            self.feature_subset if self.feature_subset is not None else range(n_attrs)
        )
        mask = [bool(header.attribute(int(idx)).isNominal()) for idx in feat_indices]
        if self.include_target_in_topology:
            mask.append(bool(header.classAttribute().isNominal()))
        self._stream_nominal_mask: np.ndarray | None = np.asarray(mask, dtype=bool)
        self._active_nominal_mask: np.ndarray | None = self._stream_nominal_mask.copy()

        # Runtime detectors (live CapyMOA BaseDriftDetector instances so
        # detection_index/warning_index/idx/events stay intact across resets;
        # MOA detectors reset via Java .copy(), never copy.deepcopy).
        self._drift_has_warning_zone: bool = _detector_has_warning_zone(
            self.drift_detector
        )
        self._drift_java_template = _capture_detector_java_template(self.drift_detector)
        _reset_detector_state(
            self.drift_detector,
            self._drift_java_template,
            clean_history=(self.drift_detector.idx > 0),
        )
        self._drift_detector = self.drift_detector
        if warning_detection_method is None and not self._drift_has_warning_zone:
            from capymoa.drift.detectors import ADWIN

            auto_warn = ADWIN(delta=0.01)
            self._warning_java_template = _capture_detector_java_template(auto_warn)
            self.warning_detector = auto_warn
            self._warning_detector = auto_warn
        elif warning_detection_method is None or (
            warning_detection_method is drift_detection_method
        ):
            self.warning_detector = self.drift_detector
            self._warning_java_template = None
            self._warning_detector = self.drift_detector
        else:
            self._warning_java_template = _capture_detector_java_template(
                warning_detection_method
            )
            _reset_detector_state(
                warning_detection_method,
                self._warning_java_template,
                clean_history=(warning_detection_method.idx > 0),
            )
            self.warning_detector = warning_detection_method
            self._warning_detector = self.warning_detector

        # Mahalanobis state
        self._inv_cov: np.ndarray | None = inv_cov_arr

        # Active topology & learners (probe snapshot capability eagerly in __init__)
        self._active_distillator: _TopologyDistillator = self._create_distillator()
        first_c_model = _fresh_classifier(self._learner_template, schema)
        _ = _snapshot_classifier(first_c_model)
        self.c: _LocalLearner = _LocalLearner(first_c_model, created_at=0)
        self.b: _LocalLearner | None = _LocalLearner(
            _fresh_classifier(self._learner_template, schema), created_at=0
        )
        self.CH: list[dict[str, Any]] = []
        self.GH: dict[str, Any] | None = None
        self.GC: dict[str, Any] | None = None

        # Warning & drift tracking state
        self.c_weight: float = 1.0
        self.b_weight: float = 1.0
        self.W: list[tuple[LabeledInstance, np.ndarray]] | None = None
        self.n_samples_seen: int = 0
        self.last_drift_at: int = -1
        self.last_warning_at: int = 0
        self.detection_index: list[int] = []
        self.recurring_drift_index: list[int] = []
        self.warning_index: list[int] = []
        self.last_drift_was_false_alarm: bool = False
        self.last_drift_was_early: bool = False
        self.last_drift_was_historical: bool = False
        self.last_drift_was_inserted: bool = False
        self.last_drift_retrieved_group: int | None = None
        self._prev_warning_zone: bool = False
        self._c_temp: _LocalLearner | None = None

        if pre_training_data:
            self.pre_populate(pre_training_data)
            if (
                self.distance_metric == "Mahalanobis"
                and self.number_of_matrices == "1 matrix only"
                and self._inv_cov is None
            ):
                raise ValueError(
                    "pre_training_data must contain at least 2 finite instances to "
                    "estimate covariance for Mahalanobis '1 matrix only'."
                )
            self._active_distillator = self._create_distillator()

    def __str__(self) -> str:
        """Return the classifier display name."""
        return "GroCH"

    def __getstate__(self) -> dict[str, Any]:
        """Serialize GroCH without non-serializable Java InstanceExample wrappers."""
        state = self.__dict__.copy()
        w = state.get("W")
        if w is not None:
            state["W"] = None
            state["_serialized_W"] = [(x_raw, int(inst.y_index)) for inst, x_raw in w]
        else:
            state["_serialized_W"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore GroCH state and reconstruct ``LabeledInstance`` buffers."""
        serialized_w = state.pop("_serialized_W", None)
        self.__dict__.update(state)
        if serialized_w is not None:
            self.W = [
                (LabeledInstance.from_array(self.schema, x_raw, y_idx), x_raw)
                for x_raw, y_idx in serialized_w
            ]

    def __deepcopy__(self, memo: dict[int, Any]) -> GroCH:
        """Return an independent deep copy without calling ``deepcopy`` on MOA objects."""
        if id(self) in memo:
            return memo[id(self)]

        cloned = type(self).__new__(type(self))
        memo[id(self)] = cloned
        memo[id(self.schema)] = self.schema

        cloned_drift = _clone_detector(self.drift_detector)
        cloned_drift_tmpl = _capture_detector_java_template(cloned_drift)
        if self._warning_detector is self._drift_detector:
            cloned_warn = cloned_drift
            cloned_warn_tmpl = None
        else:
            cloned_warn = _clone_detector(self._warning_detector)
            cloned_warn_tmpl = _capture_detector_java_template(cloned_warn)

        special: dict[str, Any] = {
            "schema": self.schema,
            "_params": dict(self._params) if hasattr(self, "_params") else {},
            "_learner_template": (
                self._learner_template
                if (
                    callable(self._learner_template)
                    and not isinstance(self._learner_template, Classifier)
                )
                else _fresh_classifier(self._learner_template, self.schema)
            ),
            "_topology_template": (
                _fresh_clusterer(self._topology_template, self.schema)
                if self._topology_template is not None
                else None
            ),
            "drift_detector": cloned_drift,
            "_drift_detector": cloned_drift,
            "_drift_java_template": cloned_drift_tmpl,
            "warning_detector": cloned_warn,
            "_warning_detector": cloned_warn,
            "_warning_java_template": cloned_warn_tmpl,
            "events": Dispatcher(emits=self.emits),
            "W": (
                [
                    (
                        LabeledInstance.from_array(
                            self.schema, x_raw.copy(), int(inst.y_index)
                        ),
                        x_raw.copy(),
                    )
                    for inst, x_raw in self.W
                ]
                if self.W is not None
                else None
            ),
        }

        for key, val in self.__dict__.items():
            if key in special:
                if key == "_params" and not hasattr(self, "_params"):
                    continue
                setattr(cloned, key, special[key])
            else:
                setattr(cloned, key, copy.deepcopy(val, memo))
        return cloned

    def clone(self) -> GroCH:
        """Return an independent deep copy of this GroCH instance."""
        return copy.deepcopy(self)

    def _log(self, msg: str, level: int = 1) -> None:
        if self.console_log_level >= level:
            if level <= 1:
                logger.info("[GroCH t=%d] %s", self.n_samples_seen, msg)
            else:
                logger.debug("[GroCH t=%d] %s", self.n_samples_seen, msg)

    @staticmethod
    def _window_error(
        learner: _LocalLearner | None, fallback_cum: bool = False
    ) -> float:
        if learner is None:
            return float("nan")
        res = learner._w_results
        if not res:
            if fallback_cum and learner.cum_evaluated > 0:
                return 1.0 - (learner.cum_correct / learner.cum_evaluated)
            return float("nan")
        return 1.0 - (sum(res) / len(res))

    def _create_distillator(self) -> _TopologyDistillator:
        if self._topology_template is not None:
            clusterer = _fresh_clusterer(self._topology_template, self.schema)
            return _TopologyDistillator(
                clusterer=clusterer,
                schema=self.schema,
                feature_subset=self.feature_subset,
                include_target=self.include_target_in_topology,
                train_online=self.train_topology_online,
                max_buffer_size=self.max_topology_buffer,
            )

        gng = _GNG(
            eps_b=self.gng_eps_b,
            eps_n=self.gng_eps_n,
            max_age=self.gng_max_age,
            lambda_=self.gng_lambda,
            alpha=self.gng_alpha,
            d=self.gng_d,
            max_nodes=self.gng_max_nodes,
            dist_metric=self.gng_dist_metric.lower(),
            inv_cov=self._inv_cov,
        )
        return _TopologyDistillator(
            clusterer=gng,
            schema=self.schema,
            feature_subset=self.feature_subset,
            include_target=self.include_target_in_topology,
            train_online=self.train_topology_online,
            max_buffer_size=self.max_topology_buffer,
        )

    def _compute_mahalanobis_params(
        self,
        pre_training_data: Sequence[
            tuple[Sequence[LabeledInstance], Classifier | None]
        ],
    ) -> None:
        if not (self.number_of_matrices == "1 matrix only" and self._inv_cov is None):
            return

        rows: list[np.ndarray] = []
        for dataset, _ in pre_training_data:
            for raw_inst in dataset:
                vec = np.asarray(raw_inst.x, dtype=np.float64)
                if self.feature_subset is not None:
                    vec = vec[self.feature_subset]
                if self.include_target_in_topology:
                    if isinstance(raw_inst, LabeledInstance):
                        target_val = float(raw_inst.y_index)
                    else:
                        target_val = float(round(raw_inst.y_value))
                    vec = np.append(vec, target_val)
                if np.all(np.isfinite(vec)):
                    rows.append(vec)

        if len(rows) <= 1:
            return
        data_sub = np.vstack(rows)
        if data_sub.shape[1] == 0:
            return
        cov = np.cov(data_sub, rowvar=False, bias=True)
        if np.ndim(cov) == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        try:
            self._inv_cov = _safe_inv(cov)
        except ValueError:
            self._inv_cov = np.linalg.pinv(cov)
        self._log(f"Mahalanobis Params: data_shape={data_sub.shape}")

    def pre_populate(
        self,
        pre_training_data: Sequence[
            tuple[Sequence[LabeledInstance], Classifier | None]
        ],
    ) -> None:
        """Pre-populate the Concept History with initial concept datasets.

        :param pre_training_data: Sequence of ``(instances, base_model)`` pairs.
        """
        self._log(f"Pre-populating CH with {len(pre_training_data)} concepts")
        self._compute_mahalanobis_params(pre_training_data)

        for g_id, (dataset, base_model) in enumerate(pre_training_data):
            dist = self._create_distillator()
            template = base_model if base_model is not None else self._learner_template
            learner = _LocalLearner(
                _fresh_classifier(template, self.schema), created_at=0
            )
            for raw_inst in dataset:
                if isinstance(raw_inst, LabeledInstance):
                    inst = raw_inst
                else:
                    inst = LabeledInstance.from_array(
                        self.schema,
                        np.asarray(raw_inst.x, dtype=np.float64),
                        round(raw_inst.y_value),
                    )
                dist.learn_vector(np.asarray(inst.x, dtype=np.float64), inst.y_index)
                learner.train(inst)
            learner.last_time_used = float(learner.instances_trained)

            group_mask = (
                self._stream_nominal_mask.copy()
                if self._stream_nominal_mask is not None
                else None
            )
            if (
                group_mask is not None
                and self.include_target_in_topology
                and len(dataset) > 0
                and not isinstance(dataset[0], LabeledInstance)
            ):
                group_mask[-1] = False

            self.CH.append(
                {
                    "prototypes": dist.prototypes_array,
                    "classifiers": [learner],
                    "distillator": dist.clone(),
                    "group_id": g_id,
                    "nominal_mask": group_mask,
                }
            )
            self._log(f"Pre-populated model with {learner.instances_trained} samples")
        self._log(f"CH size after pre-population: {len(self.CH)}")

    # ------------------------------------------------------------------
    # Warning window & drift handling helpers
    # ------------------------------------------------------------------

    def _clear_window_results(self) -> None:
        if self.c._w_results is not None:
            self.c._w_results.clear()
        if self.b is not None and self.b._w_results is not None:
            self.b._w_results.clear()
        for group in self.CH:
            for learner in group["classifiers"]:
                if learner._w_results is not None:
                    learner._w_results.clear()

    def _reset_warning_window(self, starting_ww: bool = True) -> None:
        if starting_ww:
            self.b = None
            self._c_temp = None
            self._clear_window_results()
            if self.W is not None:
                for inst, x_raw in self.W:
                    if not self._train_active_on_warn:
                        self.c.train(inst)
                    self._active_distillator.learn_vector(x_raw, inst.y_index)

        self.W = None
        if self._warning_detector is not self._drift_detector or (
            "ADDM" in type(self._warning_detector).__name__
        ):
            tmpl = (
                self._warning_java_template
                if self._warning_detector is not self._drift_detector
                else self._drift_java_template
            )
            _reset_detector_state(self._warning_detector, tmpl, clean_history=False)
        self._prev_warning_zone = False

    def _start_warning_window(self) -> None:
        if self.W is not None:
            self._reset_warning_window(starting_ww=True)

        self.last_warning_at = self.n_samples_seen
        self.warning_index.append(self.n_samples_seen)
        self._log("WARNING DETECTED")
        self.events.notify(
            GroCHWarningStartEvent(
                instance_index=self.n_samples_seen,
                event_type="WARNING-START",
                ch_size=len(self.CH),
            )
        )
        self.W = []
        self._c_temp = self.c.clone()
        self._c_temp.last_time_used = float(self.n_samples_seen)
        self._c_temp.usage = 0
        self.b = _LocalLearner(
            _fresh_classifier(self._learner_template, self.schema),
            created_at=self.n_samples_seen,
        )
        self.c_weight = 1.0
        self.b_weight = 1.0

        self.c._w_results = collections.deque(maxlen=self._evaluator_width)
        self.b._w_results = collections.deque(maxlen=self._evaluator_width)
        for group in self.CH:
            for learner in group["classifiers"]:
                learner._w_results = collections.deque(maxlen=self._evaluator_width)

    def _evaluate_warning_window(self, instance: LabeledInstance) -> None:
        if self.W is None or self.b is None:
            return
        y_true = int(instance.y_index)
        for learner in (self.c, self.b):
            if learner._w_results is None:
                learner._w_results = collections.deque(maxlen=self._evaluator_width)
            y_pred = learner.predict(instance)
            learner._w_results.append(1 if int(y_pred) == y_true else 0)

        for group in self.CH:
            for learner in group["classifiers"]:
                if learner._w_results is None:
                    continue
                y_pred = learner.predict(instance)
                learner._w_results.append(1 if int(y_pred) == y_true else 0)

    def _update_weights(self, instance: LabeledInstance) -> None:
        y_true = int(instance.y_index)
        for learner, weight_attr in ((self.c, "c_weight"), (self.b, "b_weight")):
            if learner is None:
                continue
            correct = int(learner.predict(instance)) == y_true
            current = getattr(self, weight_attr)
            setattr(
                self,
                weight_attr,
                current / self.beta_penalty if correct else current * self.beta_penalty,
            )

    def _find_or_create_group(self, prototypes: np.ndarray) -> dict[str, Any]:
        group = self._find_group(
            prototypes, query_nominal_mask=self._active_nominal_mask
        )
        if group is not None:
            self._log("Matched Existing Group in CH for GC")
            return group

        self._log("Creating NEW Group in CH")
        new_dist = self._active_distillator.clone()
        g_id = len(self.CH)
        group = {
            "prototypes": new_dist.prototypes_array,
            "classifiers": [],
            "distillator": new_dist,
            "group_id": g_id,
            "nominal_mask": (
                self._active_nominal_mask.copy()
                if self._active_nominal_mask is not None
                else None
            ),
        }
        self.CH.append(group)
        return group

    def _insert_classifier_to_group(
        self, group: dict[str, Any], source_learner: _LocalLearner
    ) -> None:
        if len(group["classifiers"]) >= self.omega:
            self._remove_classifier(group)
        g_id = group["group_id"]
        self._log(
            f"INSERTING FOREGROUND MODEL into Group {g_id} "
            f"(size after: {len(group['classifiers']) + 1})",
            level=1,
        )
        snapshot = source_learner.clone()
        snapshot.last_time_used = float(self.last_warning_at)
        snapshot.usage = 0
        snapshot._w_results = None
        group["classifiers"].append(snapshot)
        if self.console_log_level >= 2:
            g_models = [
                f"#{idx}(c_at={m.created_at}, ltu={m.last_time_used}, usage={m.usage})"
                for idx, m in enumerate(group["classifiers"])
            ]
            self._log(f"  Group {g_id} classifiers: {', '.join(g_models)}", level=2)

    def _insert_into_ch(
        self,
        check_error_improvement: bool = True,
        active_improves_retrieved: bool = False,
    ) -> None:
        prototypes = self._active_distillator.prototypes_array
        n_protos = self._active_distillator.n_prototypes_created
        if n_protos < self.min_topology_size_for_drift:
            self._log("There weren't enough prototypes in the topology.", level=1)
            self.last_drift_was_inserted = False
            return

        prev_ch_len = len(self.CH)
        self.GC = self._find_or_create_group(prototypes)
        created_new = len(self.CH) > prev_ch_len

        should_add = True
        if check_error_improvement:
            should_add = (
                self.always_insert
                or (self.GC is not self.GH)
                or active_improves_retrieved
            )

        if should_add:
            source = self._c_temp if self._c_temp is not None else self.c
            self._insert_classifier_to_group(self.GC, source)
            self.last_drift_was_inserted = True
        else:
            self._log(
                "SKIPPING INSERTION: Error is not lower than best in identical group",
                level=1,
            )
            self.last_drift_was_inserted = False

        self.events.notify(
            GroCHInsertionEvent(
                instance_index=self.n_samples_seen,
                event_type="INSERTION",
                ch_size=len(self.CH),
                group_id=self.GC["group_id"] if should_add else -1,
                details={
                    "inserted": should_add,
                    "new_group": created_new,
                    "matched_group_id": -1 if created_new else self.GC["group_id"],
                },
            )
        )

        if self.update_group_topologies and self.GC is not None:
            g_id = self.GC["group_id"]
            self._log(f"Updating group {g_id} topology with active topology", level=1)
            new_top = self._active_distillator.clone()
            self.GC["distillator"] = new_top
            self.GC["prototypes"] = new_top.prototypes_array
            self.GC["nominal_mask"] = (
                self._active_nominal_mask.copy()
                if self._active_nominal_mask is not None
                else None
            )

    def _handle_drift(self, instance: LabeledInstance) -> None:
        self._log(f"DRIFT DETECTED. Current CH size: {len(self.CH)}")
        is_early_drift = self.W is None or len(self.W) < self.theta

        if not is_early_drift or self.force_early_drifts:
            if is_early_drift and (
                self.W is None
                or len(self.W) < 1
                or self.always_reset_warning_at_early_drift
            ):
                if self.W is None or self.always_reset_warning_at_early_drift:
                    self._start_warning_window()
                assert self.b is not None
                self.b.train(instance)
            elif self.b is None:
                self.b = _LocalLearner(
                    _fresh_classifier(self._learner_template, self.schema),
                    created_at=self.n_samples_seen,
                )
                if self.train_on_warn:
                    self.b.train(instance)
                self.b._w_results = collections.deque(maxlen=self._evaluator_width)

            assert self.b is not None
            if is_early_drift:
                self.GH = None
                gh_models: list[_LocalLearner] = []
                gh_prototypes = np.zeros((0, 0), dtype=np.float64)
            else:
                p_to_match = self._warning_window_array()
                retrieval_q_mask = (
                    self.CH[0].get("nominal_mask", self._stream_nominal_mask)
                    if (self.feature_subset is not None and self.CH)
                    else self._stream_nominal_mask
                )
                if self.multi_cluster:
                    matched_groups = self._find_groups(
                        p_to_match, query_nominal_mask=retrieval_q_mask
                    )
                    self.GH = (
                        self._rank_concept_history_groups(matched_groups)
                        if matched_groups
                        else None
                    )
                    if self.GH is not None:
                        self._log(
                            f"Matched Historical Group for GH (MultiCluster): "
                            f"Group {self.GH['group_id']}"
                        )
                else:
                    self.GH = self._find_group(
                        p_to_match, query_nominal_mask=retrieval_q_mask
                    )
                    if self.GH is not None:
                        self._log(
                            f"Matched Historical Group for GH (dist < {self.sigma})"
                        )
                gh_models = self.GH["classifiers"] if self.GH is not None else []
                gh_prototypes = (
                    self.GH["prototypes"]
                    if self.GH is not None
                    else np.zeros((0, 0), dtype=np.float64)
                )

            (
                new_learner,
                _,
                was_false_alarm,
                best_gh_idx,
                active_improves_retrieved,
            ) = self._select_drift(
                self.c,
                self.b,
                gh_models,
                gh_prototypes,
            )
            self.last_drift_at = self.n_samples_seen
            self.last_drift_was_false_alarm = was_false_alarm
            self.last_drift_was_early = is_early_drift
            self.last_drift_was_historical = best_gh_idx is not None
            self.last_drift_retrieved_group = (
                self.GH["group_id"]
                if (self.GH is not None and best_gh_idx is not None)
                else None
            )
            if not was_false_alarm:
                self.detection_index.append(self.n_samples_seen)
                if best_gh_idx is not None:
                    self.recurring_drift_index.append(self.n_samples_seen)

            if not was_false_alarm and best_gh_idx is not None:
                drift_event_type = "RECURRING DRIFT"
            elif not was_false_alarm:
                drift_event_type = "DRIFT TO BKG MODEL"
            elif is_early_drift:
                drift_event_type = "EARLY_DRIFT_1 - NOT ENOUGH EXAMPLES DURING WARNING"
            elif (
                self._active_distillator.n_prototypes_created_unflushed
                < self.min_topology_size_for_drift
            ):
                drift_event_type = "EARLY_DRIFT_2 - NOT ENOUGH PROTOTYPES"
            else:
                drift_event_type = "FALSE ALARM"
            self.events.notify(
                GroCHDriftEvent(
                    instance_index=self.n_samples_seen,
                    event_type=drift_event_type,
                    ch_size=len(self.CH),
                    group_id=self.last_drift_retrieved_group,
                    details={
                        "is_early": is_early_drift,
                        "was_false_alarm": was_false_alarm,
                        "was_historical": best_gh_idx is not None,
                        "retrieved_group": self.last_drift_retrieved_group,
                    },
                )
            )
            if not is_early_drift:
                self.events.notify(
                    GroCHRetrievalEvent(
                        instance_index=self.n_samples_seen,
                        event_type="RETRIEVAL",
                        ch_size=len(self.CH),
                        group_id=self.GH["group_id"] if self.GH is not None else -1,
                    )
                )

            # Capture retrieved group topology before _insert_into_ch potentially updates it
            new_distillator: _TopologyDistillator | None = None
            new_nominal_mask: np.ndarray | None = None
            if not was_false_alarm and best_gh_idx is not None and self.GH is not None:
                gh_dist = self.GH.get("distillator")
                if gh_dist is not None:
                    new_distillator = gh_dist.clone()
                gh_mask = self.GH.get("nominal_mask", self._stream_nominal_mask)
                if gh_mask is not None:
                    new_nominal_mask = gh_mask.copy()

            if is_early_drift:
                if was_false_alarm:
                    self._log("EARLY_DRIFT_1 - FALSE ALARM (Active error <= BKG error)")
                else:
                    self._log(
                        "DRIFT TO BKG MODEL (Early drift confirmed, BKG error < Active error)"
                    )

            if was_false_alarm:
                should_insert = bool(
                    self.save_classifiers_on_false_alarm and self._c_temp is not None
                )
            elif is_early_drift:
                should_insert = bool(self.insert_on_early_drift)
            else:
                should_insert = bool(self.c.instances_trained > self.beta_stability)
            self.last_drift_was_inserted = should_insert

            if should_insert:
                self._insert_into_ch(
                    check_error_improvement=True,
                    active_improves_retrieved=active_improves_retrieved,
                )

            if not was_false_alarm:
                if best_gh_idx is not None and self.GH is not None:
                    if self.train_recurring_on_w and self.W is not None:
                        for w_inst, _ in self.W:
                            new_learner.train(w_inst)
                    self.GH["classifiers"][best_gh_idx].usage += 1

                self.c = new_learner
                self.c.instances_trained = 0
                self.c.usage = 0
                self.c.cum_evaluated = 0
                self.c.cum_correct = 0
                self._c_temp = None

                if new_distillator is not None:
                    self._active_distillator = new_distillator
                    self._active_nominal_mask = new_nominal_mask
                else:
                    self._active_distillator = self._create_distillator()

                if self.W is not None:
                    for w_inst, x_raw in self.W:
                        self._active_distillator.learn_vector(x_raw, w_inst.y_index)
                    self._active_distillator.train_from_buffer()

                self.W = None
                self._clear_window_results()
                self.b = None
            else:
                self._log("FALSE ALARM ON DRIFT SIGNAL - RETAINING WARNING WINDOW")
        elif not self._drift_has_warning_zone:
            if self.b is not None:
                if (
                    self.W is not None
                    and len(self.W) == 0
                    and not self.train_after_drift_evaluation
                    and self.train_on_warn
                ):
                    self.b.train(instance)
                new_learner = self.b.clone()
            else:
                new_learner = _LocalLearner(
                    _fresh_classifier(self._learner_template, self.schema),
                    created_at=self.n_samples_seen,
                )
                if not self.train_after_drift_evaluation:
                    new_learner.train(instance)

            self.GH = None
            self.last_drift_at = self.n_samples_seen
            self.last_drift_was_false_alarm = False
            self.last_drift_was_early = True
            self.last_drift_was_historical = False
            self.last_drift_retrieved_group = None
            self.detection_index.append(self.n_samples_seen)
            self._log("DRIFT TO BKG MODEL (Early drift on warning-less detector)")
            self.events.notify(
                GroCHDriftEvent(
                    instance_index=self.n_samples_seen,
                    event_type="DRIFT TO BKG MODEL",
                    ch_size=len(self.CH),
                    group_id=None,
                    details={
                        "is_early": True,
                        "was_false_alarm": False,
                        "was_historical": False,
                        "retrieved_group": None,
                    },
                )
            )
            should_insert = bool(self.insert_on_early_drift)
            self.last_drift_was_inserted = should_insert
            if should_insert:
                self._insert_into_ch(
                    check_error_improvement=True,
                    active_improves_retrieved=False,
                )

            self.c = new_learner
            self.c.instances_trained = 0
            self.c.usage = 0
            self.c.cum_evaluated = 0
            self.c.cum_correct = 0
            self._c_temp = None
            self._active_distillator = self._create_distillator()
            if self.W is not None:
                for w_inst, x_raw in self.W:
                    self._active_distillator.learn_vector(x_raw, w_inst.y_index)
                self._active_distillator.train_from_buffer()
            self.W = None
            self._clear_window_results()
            self.b = None
        else:
            self._log("FALSE ALARM ON DRIFT SIGNAL")
            self._log("EARLY_DRIFT_1 - NOT ENOUGH EXAMPLES DURING WARNING")
            self.last_drift_at = self.n_samples_seen
            self.last_drift_was_early = True
            self.last_drift_was_false_alarm = True
            self.last_drift_was_inserted = False
            self.last_drift_was_historical = False
            self.last_drift_retrieved_group = None
            self.events.notify(
                GroCHDriftEvent(
                    instance_index=self.n_samples_seen,
                    event_type="EARLY_DRIFT_1 - NOT ENOUGH EXAMPLES DURING WARNING",
                    ch_size=len(self.CH),
                    details={
                        "is_early": True,
                        "was_false_alarm": True,
                        "was_historical": False,
                        "retrieved_group": None,
                    },
                )
            )
            if self.save_classifiers_on_false_alarm and self._c_temp is not None:
                self._insert_into_ch(check_error_improvement=False)

        _reset_detector_state(
            self._drift_detector, self._drift_java_template, clean_history=False
        )
        if self._warning_detector is not self._drift_detector:
            _reset_detector_state(
                self._warning_detector,
                self._warning_java_template,
                clean_history=False,
            )
        self._prev_warning_zone = False

    def _update_warning_and_topology_after_drift(
        self, instance: LabeledInstance, x_raw: np.ndarray, is_warning_zone: bool
    ) -> None:
        reset_by_timeout_or_eoz = False
        if self.W is not None:
            timeout = len(self.W) > self.mu
            end_of_zone = self.end_of_warning_after_warning_zone and not is_warning_zone
            if timeout or end_of_zone:
                self._log("WARNING WINDOW RESET (Timeout or end of warning zone)")
                self._reset_warning_window(starting_ww=True)
                reset_by_timeout_or_eoz = True

        if self._train_active_on_warn:
            self.c.train(instance)
        if self.W is not None:
            if self.train_on_warn and self.b is not None:
                self.b.train(instance)
            self.W.append((instance, x_raw))
        elif not reset_by_timeout_or_eoz:
            if not self._train_active_on_warn:
                self.c.train(instance)
            self._active_distillator.learn_vector(x_raw, instance.y_index)

    # ------------------------------------------------------------------
    # Main CapyMOA Classifier API
    # ------------------------------------------------------------------

    def train(self, instance: LabeledInstance) -> None:
        """Train GroCH on a single labeled instance.

        :param instance: Labeled instance from the data stream.
        """
        self.n_samples_seen += 1
        self.last_drift_was_false_alarm = False
        is_on_warning = self.W is not None
        x_raw = np.asarray(instance.x, dtype=np.float64)

        # 1. Pre-training evaluation during active warning window
        self._evaluate_warning_window(instance)

        # 2. Optional pre-drift training of active classifier
        if not self.train_after_drift_evaluation and (
            self._train_active_on_warn or not is_on_warning
        ):
            self.c.train(instance)

        y_pred = int(self.c.predict(instance))
        is_err = int(int(instance.y_index) != y_pred)
        drift_input = float(is_err)
        self.c.cum_evaluated += 1
        self.c.cum_correct += 1 - is_err

        if self.W is not None and self.b is not None:
            self._update_weights(instance)

        if not self.train_after_drift_evaluation:
            if self.W is not None:
                timeout = len(self.W) > self.mu
                end_of_zone = self.end_of_warning_after_warning_zone and not bool(
                    self._warning_detector.detected_warning()
                )
                if timeout or end_of_zone:
                    self._log("WARNING WINDOW RESET (Timeout or end of warning zone)")
                    self._reset_warning_window(starting_ww=True)
                else:
                    if self.train_on_warn and self.b is not None:
                        self.b.train(instance)
                    self.W.append((instance, x_raw))
            else:
                self._active_distillator.learn_vector(x_raw, instance.y_index)

        # 3. Update drift and warning detectors
        was_warning_zone = bool(self._warning_detector.detected_warning())
        self._drift_detector.add_element(drift_input)
        if self._warning_detector is not self._drift_detector:
            self._warning_detector.add_element(drift_input)
            warn_zone_flag = bool(self._warning_detector.detected_warning())
            warn_change_flag = bool(self._warning_detector.detected_change())
            is_warning_zone = warn_zone_flag or warn_change_flag
            is_warn_edge = (warn_change_flag and self.W is None) or (
                (not was_warning_zone) and warn_zone_flag
            )
        else:
            is_warning_zone = bool(self._warning_detector.detected_warning())
            is_warn_edge = (not was_warning_zone) and is_warning_zone

        # 4. Warning edge & drift transitions
        if is_warn_edge:
            self._start_warning_window()

        if bool(self._drift_detector.detected_change()):
            self._handle_drift(instance)

        # 5. Optional post-drift training
        if self.train_after_drift_evaluation:
            self._update_warning_and_topology_after_drift(
                instance, x_raw, is_warning_zone
            )

        self._prev_warning_zone = is_warning_zone

    def _active_predictor(self) -> _LocalLearner:
        if self.W is not None and len(self.W) >= self.theta and self.b is not None:
            if self.weighted_tests_on_warn and self.b_weight > self.c_weight:
                self._log("Predicting with BACKGROUND model")
                return self.b
            if not self.weighted_tests_on_warn and self.test_with_bkg_on_warn:
                return self.b
        return self.c

    def predict(self, instance: Instance) -> LabelIndex:
        """Predict the class label index for an instance.

        :param instance: Input instance to classify.
        :return: Predicted class index.
        """
        return int(self._active_predictor().predict(instance))

    def predict_proba(self, instance: Instance) -> LabelProbabilities:
        """Return class probability estimates for an instance.

        :param instance: Input instance to classify.
        :return: Array of class probabilities.
        """
        return self._active_predictor().predict_proba(instance)

    # ------------------------------------------------------------------
    # Concept History similarity, retrieval, eviction & selection
    # ------------------------------------------------------------------

    def _warning_window_array(self) -> np.ndarray:
        if not self.W:
            return np.zeros((0, 0), dtype=np.float64)
        rows = []
        for w_inst, x_raw in self.W:
            vec = (
                x_raw[self.feature_subset] if self.feature_subset is not None else x_raw
            )
            if self.include_target_in_topology:
                vec = np.append(vec, float(w_inst.y_index))
            if np.all(np.isfinite(vec)):
                rows.append(vec)
        if not rows:
            return np.zeros((0, 0), dtype=np.float64)
        return np.asarray(rows, dtype=np.float64)

    def _mean_nn_dist(
        self,
        p_set: np.ndarray,
        pg_set: np.ndarray,
        query_nominal_mask: np.ndarray | None = None,
        target_nominal_mask: np.ndarray | None = None,
    ) -> float:
        a = np.asarray(p_set, dtype=np.float64)
        b = np.asarray(pg_set, dtype=np.float64)
        if len(a) == 0 or len(b) == 0:
            return float("inf")

        if self.distance_metric.lower() == "mahalanobis":
            if self.number_of_matrices == "n Matrices":
                mean_d = _per_group_mahalanobis_distance(a, b)
                self._log(
                    f"    _mean_nn_dist (n Matrices): len(P)={len(a)}, len(PG)={len(b)}, "
                    f"mean={mean_d:.4f}"
                )
                return mean_d
            if self._inv_cov is not None:
                min_parts: list[np.ndarray] = []
                chunk_sz = 512
                for start in range(0, len(a), chunk_sz):
                    a_chunk = a[start : start + chunk_sz]
                    diff = a_chunk[:, None, :] - b[None, :, :]
                    temp = np.einsum("ijk,kl->ijl", diff, self._inv_cov)
                    dist_sq = np.einsum("ijl,ijl->ij", temp, diff)
                    min_parts.append(np.min(dist_sq, axis=1))
                min_dist_sq = (
                    np.concatenate(min_parts) if len(min_parts) > 1 else min_parts[0]
                )
                dist = np.sqrt(np.maximum(min_dist_sq, 0.0))
                mean_d = float(np.mean(dist))
                self._log(
                    f"    _mean_nn_dist: len(P)={len(a)}, len(PG)={len(b)}, mean={mean_d:.4f}"
                )
                return mean_d

        mean_d = _moa_euclidean_concept_distance(
            a,
            b,
            query_nominal_mask=query_nominal_mask,
            target_nominal_mask=target_nominal_mask,
        )
        self._log(
            f"    _mean_nn_dist (Euclidean): len(P)={len(a)}, len(PG)={len(b)}, mean={mean_d:.4f}"
        )
        return mean_d

    @staticmethod
    def _group_prototypes_for_match(group: dict[str, Any]) -> np.ndarray:
        distillator = group.get("distillator")
        if distillator is not None:
            return distillator.prototypes_array
        return group["prototypes"]

    def _find_group(
        self, p_set: np.ndarray, query_nominal_mask: np.ndarray | None = None
    ) -> dict[str, Any] | None:
        if not self.CH or len(p_set) == 0:
            return None
        q_mask = (
            query_nominal_mask
            if query_nominal_mask is not None
            else self._stream_nominal_mask
        )
        min_dist = float("inf")
        best_group: dict[str, Any] | None = None
        for i, group in enumerate(self.CH):
            dist = self._mean_nn_dist(
                p_set,
                self._group_prototypes_for_match(group),
                query_nominal_mask=q_mask,
                target_nominal_mask=group.get(
                    "nominal_mask", self._stream_nominal_mask
                ),
            )
            self._log(f"  Group {i} distance: {dist:.4f}", level=2)
            if dist < min_dist:
                min_dist = dist
                best_group = group

        matched_gid = (
            best_group["group_id"]
            if (best_group is not None and min_dist < self.sigma)
            else None
        )
        self._log(
            f"FindGroup: min_dist={min_dist:.4f} (threshold sigma={self.sigma}) "
            f"-> Matched Group: {matched_gid}",
            level=1,
        )
        return (
            best_group if (best_group is not None and min_dist < self.sigma) else None
        )

    def _find_groups(
        self, p_set: np.ndarray, query_nominal_mask: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        if not self.CH or len(p_set) == 0:
            return []
        q_mask = (
            query_nominal_mask
            if query_nominal_mask is not None
            else self._stream_nominal_mask
        )
        matched: list[tuple[float, dict[str, Any]]] = []
        for i, group in enumerate(self.CH):
            dist = self._mean_nn_dist(
                p_set,
                self._group_prototypes_for_match(group),
                query_nominal_mask=q_mask,
                target_nominal_mask=group.get(
                    "nominal_mask", self._stream_nominal_mask
                ),
            )
            self._log(f"  Group {i} distance: {dist:.4f}", level=2)
            if dist < self.sigma:
                matched.append((dist, group))
        matched.sort(key=lambda item: item[0])
        self._log(
            f"FindGroups (mc=True): matched {len(matched)} groups with dist < sigma={self.sigma}",
            level=1,
        )
        return [g for _, g in matched]

    def _rank_concept_history_groups(
        self, candidate_groups: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        min_err = float("inf")
        best_group: dict[str, Any] | None = None
        for group in candidate_groups:
            for learner in group.get("classifiers", []):
                err = self._window_error(learner)
                if not np.isnan(err):
                    self._log(
                        f"  Candidate from group {group['group_id']} has err={err:.4f}",
                        level=2,
                    )
                    if err < min_err:
                        self._log(
                            f"  Candidate from group {group['group_id']} improves min "
                            f"with err={err:.4f}",
                            level=2,
                        )
                        min_err = err
                        best_group = group
        return (
            best_group
            if best_group is not None
            else (candidate_groups[0] if candidate_groups else None)
        )

    def _remove_classifier(self, group: dict[str, Any]) -> None:
        classifiers: list[_LocalLearner] = group["classifiers"]
        if not classifiers:
            return
        g_id = group["group_id"]
        policy = (
            self.group_replacement_policy.lower()
            .replace("_", " ")
            .replace("-", " ")
            .strip()
        )
        if policy in ("fifo", "first in first out"):
            rem_idx = min(
                range(len(classifiers)), key=lambda i: classifiers[i].last_time_used
            )
        elif policy in ("least used model", "least used"):
            min_usage = min(m.usage for m in classifiers)
            candidates = [i for i, m in enumerate(classifiers) if m.usage == min_usage]
            rem_idx = min(candidates, key=lambda i: classifiers[i].last_time_used)
        else:
            raise ValueError(
                f"Unknown group_replacement_policy: {self.group_replacement_policy!r}."
            )

        removed = classifiers.pop(rem_idx)
        self.events.notify(
            GroCHEvictionEvent(
                instance_index=self.n_samples_seen,
                event_type="EVICTION",
                ch_size=len(self.CH),
                group_id=g_id,
                details={"policy": policy, "evicted_idx": rem_idx},
            )
        )
        self._log(
            f"RemoveClassifier in Group {g_id} (Policy='{policy}'): evicted idx={rem_idx} "
            f"(c_at={removed.created_at}, ltu={removed.last_time_used}, usage={removed.usage}). "
            f"Size: {len(classifiers) + 1} -> {len(classifiers)}",
            level=1,
        )

    def _select_drift(
        self,
        c: _LocalLearner,
        b: _LocalLearner,
        gh_models: list[_LocalLearner],
        gh_prototypes: np.ndarray,
        *,
        allow_false_alarm: bool = True,
    ) -> tuple[_LocalLearner, np.ndarray, bool, int | None, bool]:
        err_c = self._window_error(c, fallback_cum=self.active_better_when_bkg_nan)
        err_b = self._window_error(b, fallback_cum=False)

        if self.active_better_when_bkg_nan:
            active_improves_bkg = (not np.isnan(err_c)) and (
                np.isnan(err_b) or err_c <= err_b
            )
        else:
            active_improves_bkg = (
                (not np.isnan(err_c)) and (not np.isnan(err_b)) and (err_c <= err_b)
            )

        has_recurring = False
        best_idx: int | None = None
        best_gh_err = float("nan")
        active_improves_retrieved = False

        if gh_models:
            gh_errs = [self._window_error(m) for m in gh_models]
            valid = [i for i, err in enumerate(gh_errs) if not np.isnan(err)]
            if valid:
                min_gh_err = min(gh_errs[i] for i in valid)
                tied = [i for i in valid if gh_errs[i] == min_gh_err]
                if len(tied) == 1:
                    best_idx = tied[0]
                elif self.priority_of_recurring.lower() == "old":
                    best_idx = min(tied, key=lambda i: gh_models[i].last_time_used)
                else:
                    best_idx = max(tied, key=lambda i: gh_models[i].last_time_used)

                has_recurring = True
                best_gh_err = gh_errs[best_idx]
                active_improves_retrieved = (
                    (not np.isnan(err_c))
                    and (not np.isnan(best_gh_err))
                    and (err_c <= best_gh_err)
                )

                if self.console_log_level >= 2:
                    cand_info = [
                        f"#{i}(err={gh_errs[i]:.4f}, c_at={m.created_at}, "
                        f"ltu={m.last_time_used}, usage={m.usage})"
                        for i, m in enumerate(gh_models)
                    ]
                    self._log(
                        f"SelectDrift candidates evaluation: {', '.join(cand_info)}",
                        level=2,
                    )
                    self._log(
                        f"  err_c={err_c:.4f}, err_b={err_b:.4f}, min_gh_err={min_gh_err:.4f}",
                        level=2,
                    )

        empty_protos = np.zeros((0, 0), dtype=np.float64)
        if allow_false_alarm and active_improves_bkg:
            active_improves_recurring = (
                active_improves_retrieved if has_recurring else True
            )
            if has_recurring and not active_improves_recurring and best_idx is not None:
                self._log(
                    f"SelectDrift: TRANSITION TO HISTORICAL MODEL "
                    f"(selected #{best_idx}, err={best_gh_err:.4f})",
                    level=1,
                )
                return (
                    gh_models[best_idx].clone(),
                    gh_prototypes,
                    False,
                    best_idx,
                    active_improves_retrieved,
                )
            self._log(
                f"SelectDrift: FALSE ALARM - Retaining Foreground "
                f"(err_c={err_c:.4f} <= err_b={err_b:.4f})",
                level=1,
            )
            return c, empty_protos, True, None, True

        ch_improves_bkg = (
            has_recurring
            and best_idx is not None
            and (not np.isnan(best_gh_err))
            and (np.isnan(err_b) or best_gh_err <= err_b)
            and (allow_false_alarm or not active_improves_retrieved)
        )
        if ch_improves_bkg and best_idx is not None:
            self._log(
                f"SelectDrift: TRANSITION TO HISTORICAL MODEL "
                f"(selected #{best_idx}, err={best_gh_err:.4f})",
                level=1,
            )
            return (
                gh_models[best_idx].clone(),
                gh_prototypes,
                False,
                best_idx,
                active_improves_retrieved,
            )

        self._log("SelectDrift: TRANSITION TO BACKGROUND MODEL", level=1)
        return b.clone(), empty_protos, False, None, active_improves_retrieved
