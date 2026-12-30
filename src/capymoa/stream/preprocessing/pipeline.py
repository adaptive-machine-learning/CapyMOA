from __future__ import annotations

from abc import abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from operator import is_
from types import MethodType
from typing import Any, NamedTuple, Protocol

import numpy as np

from capymoa.base import Classifier, Regressor
from capymoa.base._seed import resolve_seed
from capymoa.core import (
    Instance,
    LabeledInstance,
    LabelIndex,
    LabelProbabilities,
    RegressionInstance,
    TargetValue,
)
from capymoa.drift.base_detector import BaseDriftDetector

from .._stream import Schema
from .transformer import Transformer


class PipelineElement(Protocol):
    """Basic building block for pipelines."""

    @abstractmethod
    def pass_forward(self, instance: Instance) -> Instance:
        raise NotImplementedError

    @abstractmethod
    def pass_forward_predict(
        self, instance: Instance, prediction=None
    ) -> tuple[Instance, Any]:
        raise NotImplementedError

    def get_schema(self) -> Schema | None:
        """Return the schema of instances leaving this element.

        Returns ``None`` when the element neither knows nor alters the schema --
        a drift detector, for instance. The default is ``None`` so that existing
        :class:`PipelineElement` implementations keep working unchanged.
        """
        return None

    def get_input_schema(self) -> Schema | None:
        """Return the schema of instances this element expects to receive.

        Defaults to :meth:`get_schema`, which is correct for every element that
        does not alter the attribute set.
        """
        return self.get_schema()

    @abstractmethod
    def __str__(self):
        raise NotImplementedError


def _keeps(owner: Any, name: str, base: type) -> bool:
    """Return whether the method ``name`` of ``owner`` is still the one in ``base``.

    Checks the object, not its class: the method may be set on the object, and
    the class of a stub or a proxy may not have it.
    """
    return getattr(owner, name) == MethodType(getattr(base, name), owner)


class ClassifierPipelineElement(PipelineElement):
    """
    Pipeline element that wraps around a classifier
    """

    def __init__(self, learner: Classifier):
        """Initialize the pipeline element with a classifier.

        :param learner: Classifier associated with this pipeline element.
        """
        self.learner = learner

    def pass_forward(self, instance: Instance) -> Instance:
        """Train the learner on an instance and return it.

        :param instance: Instance to train on.
        :returns: The input instance.
        """
        self.learner.train(instance)
        return instance

    def pass_forward_predict(
        self, instance: Instance, prediction: Any = None
    ) -> tuple[Instance, Any]:
        """Return the instance and the learner's prediction.

        The incoming ``prediction`` argument is ignored.

        :param instance: Instance to classify.
        :param prediction: Previous pipeline prediction, if any.
        :returns: The input instance and the classifier's prediction.
        """
        return instance, self.learner.predict(instance)

    def _train_recorded(self, instance: Instance) -> None:
        """Train the learner on an instance the pipeline predicted for."""
        self.learner.train(instance)

    def _predict_now(self, instance: Instance) -> Any:
        """Ask the learner again, for an instance the pipeline predicted for."""
        return self.learner.predict(instance)

    def _predict_with_proba(
        self, instance: Instance
    ) -> tuple[Any, LabelProbabilities | None]:
        """Return the learner's prediction, and its probabilities if it used them.

        A classifier that keeps the default ``predict`` picks the class with
        the highest probability, so its probabilities can be reused, unless
        this element overrides :meth:`predict_proba`.
        """
        if _keeps(self.learner, "predict", Classifier) and _keeps(
            self, "predict_proba", ClassifierPipelineElement
        ):
            proba = self.learner.predict_proba(instance)
            return int(np.argmax(proba)), proba
        return self.learner.predict(instance), None

    def predict_proba(self, instance: Instance) -> LabelProbabilities:
        """Return the learner's class probabilities for an instance.

        :param instance: Instance to classify.
        :returns: One probability per class.
        """
        return self.learner.predict_proba(instance)

    def get_schema(self) -> Schema | None:
        """Return the schema the wrapped classifier expects; learners do not alter it."""
        return getattr(self.learner, "schema", None)

    def __str__(self):
        return f"PE({self.learner!s})"


class RegressorPipelineElement(PipelineElement):
    """
    Pipeline element that wraps around a regressor
    """

    def __init__(self, learner: Regressor):
        """Initialize the pipeline element with a regressor.

        :param learner: Regressor associated with this pipeline element.
        """
        self.learner = learner

    def pass_forward(self, instance: Instance) -> Instance:
        """Train the learner on an instance and return it.

        :param instance: Instance to train on.
        :returns: The input instance.
        """
        self.learner.train(instance)
        return instance

    def pass_forward_predict(
        self, instance: Instance, prediction=None
    ) -> tuple[Instance, Any]:
        """Return the instance and the regressor's prediction.

        The incoming ``prediction`` argument is ignored.

        :param instance: Instance to use for prediction.
        :param prediction: Previous pipeline prediction, if any.
        :returns: The input instance and the regressor's prediction.
        """
        return instance, self.learner.predict(instance)

    def _train_recorded(self, instance: Instance) -> None:
        """Train the learner on an instance the pipeline predicted for."""
        self.learner.train(instance)

    def _predict_now(self, instance: Instance) -> Any:
        """Ask the learner again, for an instance the pipeline predicted for."""
        return self.learner.predict(instance)

    def get_schema(self) -> Schema | None:
        """Return the schema the wrapped regressor expects; learners do not alter it."""
        return getattr(self.learner, "schema", None)

    def __str__(self):
        return f"PE({self.learner!s})"


class TransformerPipelineElement(PipelineElement):
    """
    Pipeline element that wraps around a transformer
    """

    def __init__(self, transformer: Transformer):
        """Initialize the pipeline element with a transformer.

        :param transformer: Transformer associated with this pipeline element.
        """
        self.transformer = transformer

    def pass_forward(self, instance: Instance) -> Instance:
        """Transform an instance, then train the transformer on it.

        Transforming first means the transformer's output for an instance
        never depends on that instance's own label.

        :param instance: Input instance.
        :returns: Transformed instance.
        """
        transformed = self.transformer.transform_instance(instance)
        self.transformer.train(instance)
        return transformed

    def _train_recorded(self, instance: Instance) -> None:
        """Train the transformer on an instance it transformed to predict.

        It does not transform the instance again.
        """
        self.transformer.train(instance)

    def pass_forward_predict(
        self, instance: Instance, prediction: Any = None
    ) -> tuple[Instance, Any]:
        """Transform the instance and pass the prediction through unchanged.

        :param instance: Input instance.
        :param prediction: Prediction to pass through.
        :returns: Transformed instance and unchanged prediction.
        """
        return self.transformer.transform_instance(instance), prediction

    def get_schema(self) -> Schema | None:
        """Return the schema of instances leaving the wrapped transformer."""
        return self.transformer.get_schema()

    def get_input_schema(self) -> Schema | None:
        """Return the schema the wrapped transformer expects to receive."""
        return self.transformer.get_input_schema()

    def __str__(self):
        return f"PE({self.transformer!s})"


class DriftDetectorPipelineElement(PipelineElement):
    """
    Pipeline element that wraps around a drift detector
    """

    def __init__(
        self,
        drift_detector: BaseDriftDetector,
        prepare_drift_detector_input_func: Callable,
    ):
        """Initialize the pipeline element with a drift detector.

        The input preparation function must accept an instance and a prediction,
        for example ``prediction_is_correct(instance, pred)``. Its return value
        is passed to the drift detector.

        :param drift_detector: Drift detector to wrap.
        :param prepare_drift_detector_input_func: Function that prepares the
            value passed to the drift detector.
        """
        self.drift_detector = drift_detector
        self.prepare_drift_detector_input_func = prepare_drift_detector_input_func

    def pass_forward(self, instance: Instance) -> Instance:
        """Return the instance unchanged.

        The drift detector is updated by :meth:`pass_forward_predict`.

        :param instance: Input instance.
        :returns: The input instance.
        """
        return instance

    def pass_forward_predict(
        self, instance: Instance, prediction: Any = None
    ) -> tuple[Instance, Any]:
        """Update the detector and pass the instance and prediction through.

        The prediction may be ``None``, a classifier or regressor prediction,
        or another value accepted by
        ``prepare_drift_detector_input_func``.

        :param instance: Input instance.
        :param prediction: Prediction from earlier pipeline elements.
        :returns: The input instance and prediction.
        """
        drift_detector_input = self.prepare_drift_detector_input_func(
            instance, prediction
        )
        self.drift_detector.add_element(drift_detector_input)
        return instance, prediction

    def _train_recorded(self, instance: Instance) -> None:
        """Do nothing: the detector was updated when the pipeline predicted."""

    def __str__(self):
        return f"PE({self.drift_detector!s})"


#: Elements whose recorded work a pipeline reuses, unless a subclass overrides
#: how instances pass through.
_BUILT_IN_ELEMENTS = (
    ClassifierPipelineElement,
    RegressorPipelineElement,
    TransformerPipelineElement,
    DriftDetectorPipelineElement,
)


class _Step(NamedTuple):
    """What one element did with an instance when the pipeline predicted."""

    element: PipelineElement
    #: The instance leaving the element.
    instance: Instance
    #: The prediction leaving the element.
    prediction: Any
    #: The elements that were inside a pipeline recorded as one step. ``None``
    #: for any other element.
    inside: list[PipelineElement] | None

    def is_for(self, element: PipelineElement) -> bool:
        """Return whether the step still describes ``element``.

        It does not if an element was added to a pipeline recorded as one
        step, or removed from it or replaced.
        """
        if self.element is not element:
            return False
        if self.inside is None:
            return True
        inside = _inside(element)
        return len(self.inside) == len(inside) and all(map(is_, self.inside, inside))


class _Entry(NamedTuple):
    """The work a pipeline did to predict for one instance."""

    #: The instance the pipeline predicted for.
    instance: Instance
    prediction: Any
    steps: list[_Step]


def _prediction_source(steps: list[_Step]) -> int | None:
    """Return the position of the learner that gives the pipeline's prediction.

    ``None`` if there is no learner that can be asked again, or a custom
    element after the last one might change the prediction.
    """
    source = None
    for i, step in enumerate(steps):
        if not _kind(step.element).built_in_predict:
            source = None
        elif hasattr(step.element, "_predict_now"):
            source = i
    return source


class _Kind(NamedTuple):
    """How a pipeline treats an element, for predicting and for training.

    A subclass that overrides ``pass_forward`` trains its own way but predicts
    as usual.
    """

    #: A pipeline, whatever it overrides.
    pipeline: bool
    #: A pipeline whose ``pass_forward_predict`` is the usual one: predicting
    #: enters it and records its elements' steps.
    enter_predict: bool
    #: A pipeline whose ``pass_forward`` is the usual one: training enters it.
    enter_train: bool
    #: A built-in element whose ``pass_forward_predict`` is the usual one: its
    #: learner may be asked again.
    built_in_predict: bool
    #: A built-in element with both methods the usual ones: training may reuse
    #: its recorded step. An own ``pass_forward_predict`` may have returned an
    #: instance that is only for predicting.
    built_in_train: bool


_kinds: dict[type, _Kind] = {}


def _kind(element: Any) -> _Kind:
    """Return how a pipeline treats ``element``.

    Cached by class, because isinstance is slow on classes derived from a
    Protocol. So it does not notice a method set on one element object.
    """
    cls = type(element)
    kind = _kinds.get(cls)
    if kind is None:
        base = next(
            (b for b in (BasePipeline, *_BUILT_IN_ELEMENTS) if issubclass(cls, b)),
            None,
        )
        same_predict = (
            base is not None and cls.pass_forward_predict is base.pass_forward_predict
        )
        same_train = base is not None and cls.pass_forward is base.pass_forward
        pipeline = base is BasePipeline
        kind = _Kind(
            pipeline=pipeline,
            enter_predict=pipeline and same_predict,
            enter_train=pipeline and same_train,
            built_in_predict=not pipeline and same_predict,
            built_in_train=not pipeline and same_predict and same_train,
        )
        _kinds[cls] = kind
    return kind


def _inside(pipeline: Any) -> list[PipelineElement]:
    """Return the elements inside ``pipeline``, at any depth.

    A subclass that overrides both methods may have no ``elements`` at all.
    """
    inside = []
    for element in getattr(pipeline, "elements", ()):
        inside.append(element)
        if _kind(element).pipeline:
            inside += _inside(element)
    return inside


def _contains_classifier(element: Any) -> bool:
    """Return whether ``element`` is or contains a classifier."""
    if _kind(element).pipeline:
        return any(isinstance(e, ClassifierPipelineElement) for e in _inside(element))
    return isinstance(element, ClassifierPipelineElement)


#: The learners asked in one call: the position of each learner's step, and
#: its probabilities if it gave them.
_Asked = dict[int, Any]


def _ask(element: Any, instance: Instance, position: int, asked: _Asked) -> Any:
    """Ask a learner for its prediction, and record that it was asked."""
    if hasattr(element, "_predict_with_proba"):
        prediction, asked[position] = element._predict_with_proba(instance)
    else:
        prediction, asked[position] = element._predict_now(instance), None
    return prediction


def _current_prediction(steps: list[_Step], prediction: Any, asked: _Asked) -> Any:
    """Return what the learner that gave ``prediction`` predicts now.

    ``prediction`` is returned unchanged if it cannot be asked again.
    """
    source = _prediction_source(steps)
    if source is None:
        return prediction
    return _ask(steps[source].element, steps[source].instance, source, asked)


class _Replay:
    """Hands out recorded steps while they belong to the elements being trained.

    Once a step does not match, or the steps run out, it hands out nothing
    more, so the rest of the instance is processed as new.
    """

    def __init__(self, steps: list[_Step]):
        self._steps = iter(steps)
        self._stopped = False
        #: Whether the prediction was refreshed before the first new step.
        self.refreshed = False

    def next_for(self, element: PipelineElement) -> _Step | None:
        """Return the recorded step for ``element``, or ``None``."""
        if self._stopped:
            return None
        step = next(self._steps, None)
        if step is None or not step.is_for(element):
            self._stopped = True
            return None
        return step

    def stop(self) -> None:
        """Hand out nothing more."""
        self._stopped = True


def _key(instance: Instance) -> bytes:
    """Return the key that recognises an instance by its feature values."""
    return instance.x.tobytes()


def _with_label(instance: Instance, labeled: Instance) -> Instance:
    """Return ``instance`` with the label or target value of ``labeled``.

    An instance stored when the pipeline predicted may have no label, because
    the label arrives later. It is rebuilt only if its label differs.
    """
    if isinstance(labeled, LabeledInstance):
        if (
            isinstance(instance, LabeledInstance)
            and instance.y_index == labeled.y_index
        ):
            return instance
        return LabeledInstance.from_array(instance.schema, instance.x, labeled.y_index)
    if isinstance(labeled, RegressionInstance):
        if (
            isinstance(instance, RegressionInstance)
            and instance.y_value == labeled.y_value
        ):
            return instance
        return RegressionInstance.from_array(
            instance.schema, instance.x, labeled.y_value
        )
    return instance


def _with_labels(steps: list[_Step], labeled: Instance) -> list[_Step]:
    """Give every stored instance the label of ``labeled``, rebuilding each once."""
    relabeled: dict[int, Instance] = {}
    result = []
    for step in steps:
        key = id(step.instance)
        if key not in relabeled:
            relabeled[key] = _with_label(step.instance, labeled)
        result.append(step._replace(instance=relabeled[key]))
    return result


class BasePipeline(PipelineElement):
    """
    The base class for other types of pipelines. Supports transformers and drift detectors.

    **Each instance is processed once, with the exceptions below.** A
    :class:`ClassifierPipeline` or :class:`RegressorPipeline` remembers the
    work it did to predict for an instance, until it trains on that instance.
    Training then reuses that work. Each transformer transforms the instance
    once, and each drift detector sees it once, however many times the
    pipeline predicts for it. The learners train on the instances they
    predicted for.

    Predicting again for a waiting instance asks the learner again, so
    ``predict`` and ``predict_proba`` follow the learner as it is now. Drift
    detectors saw only the first prediction. One call asks each learner once,
    with one exception: ``predict_proba`` may ask the last classifier for both
    a prediction and probabilities, if the classifier overrides ``predict`` or
    its element overrides ``predict_proba``.

    The pipeline recognises an instance by its feature values, so the label
    may arrive later, on a different object. Two instances with the same
    feature values that are waiting for their labels at the same time share
    the work done for the first one.

    At most ``max_pending`` instances are remembered. If more are waiting, the
    oldest is forgotten, and when it trains it is processed again as a new
    instance, so its transformers see it twice.

    If the elements change while an instance waits, for example because one is
    added to a nested pipeline, the steps before the change are kept. The new
    step and the steps after it are processed as new, the next time the
    pipeline predicts or trains on the instance. The new step gets the
    learner's current prediction. Steps after it may see the instance twice.
    Adding an element to the pipeline itself forgets its waiting instances, so
    every step may see them twice.

    A custom :class:`PipelineElement` keeps its own behaviour: ``train`` calls
    its ``pass_forward`` and uses what it returns. So does a subclass of a
    built-in element or pipeline that overrides ``pass_forward`` or
    ``pass_forward_predict``. If it overrides only ``pass_forward``, it still
    predicts as usual. If it overrides ``pass_forward_predict``, it counts as
    one step and hides the learners inside it: ``predict_proba`` raises if the
    last classifier is one of them, because that classifier may have predicted
    for a different instance.

    A :class:`ClassifierPipeline` or :class:`RegressorPipeline` subclass that
    overrides one of these methods keeps it too: ``predict`` or ``train``
    calls the override, without remembering the work, and ``predict_proba``
    raises if it overrides ``pass_forward_predict``.

    Custom elements have two costs:

    * The steps after a custom element are processed again when the pipeline
      trains, so they see a predicted instance twice, even if the custom
      element returns it unchanged. A stateful transformer after it may give
      the learner a different instance for training than for predicting.
    * If a custom element comes after the last learner, or hides it,
      predicting again returns the first prediction, because asking again
      would call the custom element again. ``predict_proba`` still asks a
      learner that is not hidden, so the two can disagree.

    Only the pipeline whose ``predict`` or ``train`` you call remembers
    instances. A pipeline nested inside it does not.
    """

    def __init__(
        self,
        pipeline_elements: list[PipelineElement] | None = None,
        schema: Schema | None = None,
        random_seed: int | None = None,
        validate_schema: bool = True,
        max_pending: int = 10_000,
    ):
        """Initialize the pipeline with its elements and input schema.

        :param pipeline_elements: Elements to add to the pipeline, in order.
        :param schema: Schema of input instances. If omitted, it is inferred
            from the first element that defines one.
        :param random_seed: Seed reported to satisfy the learner interface.
            The pipeline does not draw from it; its elements carry their own
            seeds.
        :param validate_schema: If ``True``, raise :class:`ValueError` when an
            added element expects a schema incompatible with the current output
            schema.
        :param max_pending: The most instances the pipeline remembers between
            predicting for them and training on them.
        """
        if max_pending < 0:
            raise ValueError(f"max_pending must be 0 or more, got {max_pending}.")
        self._input_schema = schema
        self._random_seed = resolve_seed(random_seed)
        self.validate_schema = validate_schema
        self.max_pending = max_pending
        self._pending: OrderedDict[bytes, _Entry] = OrderedDict()
        # Added one at a time so that elements passed here are checked against
        # each other exactly as elements appended later are.
        self.elements: list[PipelineElement] = []
        for element in pipeline_elements or []:
            self.add_pipeline_element(element)

    @property
    def random_seed(self) -> int:
        """The seed reported to satisfy the learner interface."""
        return self._random_seed

    @property
    def schema(self) -> Schema | None:
        """The schema of instances the pipeline consumes.

        This is the *input* schema, because that is what
        :class:`capymoa.base.Classifier` and :class:`capymoa.base.Regressor`
        mean by ``schema``: the instances handed to ``train`` and ``predict``.
        What the pipeline emits downstream may differ, and is reported by
        :meth:`get_schema`.

        Defined as a property so that it keeps up with elements added after
        construction.
        """
        return self.get_input_schema()

    @schema.setter
    def schema(self, value: Schema | None) -> None:
        """Set the schema of instances entering the pipeline.

        Validated against the first element the same way :meth:`add_pipeline_element`
        validates a new element against what the pipeline currently emits --
        otherwise this setter would be an unchecked back door around the
        compatibility check ``add_pipeline_element`` enforces.
        """
        if self.validate_schema and value is not None and self.elements:
            incoming = self.elements[0].get_input_schema()
            if incoming is not None and not incoming.is_compatible_with(value):
                differences = "; ".join(incoming.describe_difference(value))
                raise ValueError(
                    f"Cannot set schema on the pipeline: {self.elements[0]} "
                    f"expects a different schema ({differences}). Pass "
                    "validate_schema=False to the pipeline to skip this check."
                )
        self._input_schema = value

    def get_input_schema(self) -> Schema | None:
        """Return the schema of instances entering the pipeline.

        This is the schema of the first element that knows one, unless it was
        given explicitly at construction.
        """
        if self._input_schema is not None:
            return self._input_schema
        for element in self.elements:
            schema = element.get_input_schema()
            if schema is not None:
                return schema
        return None

    def get_schema(self) -> Schema | None:
        """Return the schema of instances leaving the pipeline.

        This is the schema of the last element that knows one, so a pipeline
        nested inside another reports what its own last element produces. Falls
        back to the input schema when no element alters it, and is ``None`` for
        an empty pipeline with no declared schema.
        """
        for element in reversed(self.elements):
            schema = element.get_schema()
            if schema is not None:
                return schema
        return self._input_schema

    def _check_schema_compatibility(self, element: PipelineElement) -> None:
        """Raise if ``element`` cannot consume what the pipeline currently emits.

        Silently accepts the case where either side does not know its schema --
        an unknown schema is not evidence of a mismatch.
        """
        if not self.validate_schema:
            return
        outgoing = self.get_schema()
        incoming = element.get_input_schema()
        if outgoing is None or incoming is None:
            return
        if incoming.is_compatible_with(outgoing):
            return
        differences = "; ".join(incoming.describe_difference(outgoing))
        raise ValueError(
            f"Cannot add {element} to the pipeline: it expects a different "
            f"schema than the pipeline produces ({differences}). Pass "
            "validate_schema=False to the pipeline to skip this check."
        )

    def add_pipeline_element(self, element: PipelineElement):
        """Append an element to the pipeline.

        :param element: Pipeline element to append.
        :returns: This pipeline.
        :raises ValueError: If the element's input schema is incompatible with
            the schema currently leaving the pipeline and schema validation is
            enabled.
        """
        self._check_schema_compatibility(element)
        self.elements.append(element)
        # Every step sees the waiting instances again.
        self._pending.clear()
        return self

    def add_transformer(self, transformer: Transformer):
        """Append a transformer to the pipeline.

        :param transformer: Transformer to append.
        :returns: This pipeline.
        """
        assert isinstance(transformer, Transformer), (
            "Please provide a Transformer object"
        )
        return self.add_pipeline_element(TransformerPipelineElement(transformer))

    def add_drift_detector(
        self,
        drift_detector: BaseDriftDetector,
        prepare_drift_detector_input_func: Callable,
    ):
        """Append a drift detector to the pipeline.

        .. note::
            This parameter was called ``get_drift_detector_input_func`` in
            earlier releases. It now matches the name
            :class:`DriftDetectorPipelineElement` has always used for the same
            argument because the mismatch between the two names was a trap.
            Passing the old keyword raises ``TypeError``; pass the argument
            positionally or use the new name.

        The input preparation function must accept an instance and a prediction,
        for example ``prediction_is_correct(instance, pred)``. Its return value
        is passed to the drift detector.

        :param drift_detector: Drift detector to append.
        :param prepare_drift_detector_input_func: Function that prepares the
            value passed to the drift detector.
        :returns: This pipeline.

        See Also
        --------
        capymoa.drift.monitors : Ready-made input functions.

        """
        assert isinstance(drift_detector, BaseDriftDetector)
        return self.add_pipeline_element(
            DriftDetectorPipelineElement(
                drift_detector, prepare_drift_detector_input_func
            )
        )

    def pass_forward(self, instance: Instance) -> Instance:
        """Pass an instance through all pipeline elements.

        Elements may transform the instance.

        :param instance: Instance to pass through the pipeline.
        :returns: Instance produced by the final pipeline element.
        """
        inst = instance
        for i, element in enumerate(self.elements):
            inst = element.pass_forward(inst)
        return inst

    def pass_forward_predict(
        self, instance: Instance, prediction: Any = None
    ) -> tuple[Instance, Any]:
        """Pass an instance and prediction through all pipeline elements.

        Use this to place a change detector after a pipeline that produces
        predictions. A base pipeline usually passes the prediction through
        unchanged.

        :param instance: Input instance.
        :param prediction: Prediction to pass through the pipeline.
        :returns: Instance and prediction produced by the final element.
        """
        inst = instance
        pred = prediction
        for i, element in enumerate(self.elements):
            inst, pred = element.pass_forward_predict(inst, pred)
        return inst, pred

    def _predict_steps(
        self,
        instance: Instance,
        prediction: Any,
        steps: list[_Step],
        replay: _Replay | None,
        asked: _Asked,
    ) -> tuple[Instance, Any]:
        """Predict as :meth:`pass_forward_predict` does, recording each step.

        A nested pipeline records its steps in the same list. With ``replay``,
        steps recorded earlier are reused while they match, and the rest is
        processed as new. The first new step gets the learner's current
        prediction, not the recorded one. ``asked`` records each learner
        asked, so the call does not ask it again.
        """
        inst = instance
        pred = prediction
        for element in self.elements:
            kind = _kind(element)
            if kind.enter_predict:
                inst, pred = element._predict_steps(inst, pred, steps, replay, asked)  # type: ignore[attr-defined]
                continue
            step = None if replay is None else replay.next_for(element)
            if step is None:
                if replay is not None and not replay.refreshed:
                    replay.refreshed = True
                    pred = _current_prediction(steps, pred, asked)
                if kind.built_in_predict and hasattr(element, "_predict_now"):
                    pred = _ask(element, inst, len(steps), asked)
                else:
                    inst, pred = element.pass_forward_predict(inst, pred)
                inside = _inside(element) if kind.pipeline else None
                step = _Step(element, inst, pred, inside)
            else:
                inst, pred = step.instance, step.prediction
            steps.append(step)
        return inst, pred

    def _train_steps(self, instance: Instance, replay: _Replay) -> Instance:
        """Train as :meth:`pass_forward` does, reusing the recorded steps.

        A built-in element with a recorded step trains without redoing the
        work: a transformer does not transform again. A custom element, or one
        that overrides either method, gets :meth:`pass_forward` as before, and
        the instance it returns moves on, so the rest is processed as new. So
        is everything after a step that does not match, for example because an
        element was added to a nested pipeline.
        """
        inst = instance
        for element in self.elements:
            kind = _kind(element)
            if kind.enter_train:
                inst = element._train_steps(inst, replay)  # type: ignore[attr-defined]
                continue
            if kind.enter_predict:
                # A pipeline that trains its own way: its recorded steps are
                # not used, and the rest is processed as new.
                inst = element.pass_forward(inst)
                replay.stop()
                continue
            step = replay.next_for(element)
            if step is None or not kind.built_in_train:
                inst = element.pass_forward(inst)
                if step is not None:
                    # A custom element: what it returns replaces the record.
                    replay.stop()
                continue
            element._train_recorded(inst)  # type: ignore[attr-defined]
            inst = step.instance
        return inst

    def _entry(self, instance: Instance) -> tuple[_Entry, _Asked]:
        """Return the work done to predict for an instance, doing it if needed.

        Also returns the learners asked just now. For a waiting instance, the
        steps that still match the elements are kept, and the rest is done
        again.
        """
        key = _key(instance)
        replay = None
        waiting = self._pending.get(key)
        if waiting is not None:
            instance = waiting.instance
            replay = _Replay(waiting.steps)
        steps: list[_Step] = []
        asked: _Asked = {}
        _inst, pred = self._predict_steps(instance, None, steps, replay, asked)
        entry = _Entry(instance, pred, steps)
        self._pending[key] = entry
        while len(self._pending) > self.max_pending:
            self._pending.popitem(last=False)
        return entry, asked

    def _predict(self, instance: Instance) -> Any:
        """Return the prediction for an instance, asking the learner again if needed.

        An instance seen before is not processed again, but its learner is
        asked again, so the prediction follows the learner as it is now. A
        pipeline that overrides ``pass_forward_predict`` calls it instead.
        """
        if not _kind(self).enter_predict:
            return self.pass_forward_predict(instance)[1]
        entry, asked = self._entry(instance)
        source = _prediction_source(entry.steps)
        if source is None or source in asked:
            return entry.prediction
        step = entry.steps[source]
        return step.element._predict_now(step.instance)  # type: ignore[attr-defined]

    def _train(self, instance: Instance) -> None:
        """Train on an instance, reusing the work done to predict for it.

        A pipeline that overrides ``pass_forward`` calls it instead.
        """
        entry = self._pending.pop(_key(instance), None)
        if not _kind(self).enter_train:
            self.pass_forward(instance)
            return
        if entry is None:
            steps = []
        elif entry.instance is instance:
            # Test-then-train: the stored instances already carry this label.
            steps = entry.steps
        else:
            steps = _with_labels(entry.steps, instance)
        self._train_steps(instance, _Replay(steps))

    def __str__(self):
        return " | ".join(str(element) for element in self.elements)

    def _repr_html_(self) -> str | None:
        """Show the pipeline as a diagram in Jupyter.

        Each step is a box. Click one to see its parameters. Returns ``None`` if
        the diagram cannot be drawn, so Jupyter falls back to plain text rather
        than showing an error where the pipeline should be.
        """
        from ._html import render

        try:
            return render(self)
        except Exception:  # noqa: BLE001
            # A display hook must never raise. None makes Jupyter show plain text.
            return None


class ClassifierPipeline(BasePipeline, Classifier):
    """
    Classifier pipeline that (in addition to the functionality of BasePipeline) also acts as a classifier.
    """

    def add_classifier(self, classifier: Classifier):
        """Append a classifier to the pipeline.

        :param classifier: Classifier to append.
        :returns: This pipeline.
        """
        assert isinstance(classifier, Classifier), "Please provide a classifier object"
        return self.add_pipeline_element(ClassifierPipelineElement(classifier))

    def train(self, instance: LabeledInstance):
        """Train the pipeline on a labeled instance.

        If the pipeline predicted for this instance, the learners train on
        the instances they predicted for, and transformers do not transform it
        again, except after a custom element. See :class:`BasePipeline`.

        :param instance: Labeled instance to train on.
        :returns: This pipeline.
        """
        self._train(instance)
        return self

    def predict(self, instance: Instance) -> LabelIndex | None:
        """Predict the class label for an instance.

        :param instance: Instance to classify.
        :returns: Predicted label, or ``None`` if the pipeline has no learner.
        """
        return self._predict(instance)

    def predict_proba(self, instance: Instance) -> LabelProbabilities:
        """Return the class probabilities for an instance.

        The instance passes through the pipeline as in :meth:`predict`, and
        the last classifier in the pipeline gives the probabilities.

        Calling both :meth:`predict` and this method for the same instance
        processes it once, so each transformer and drift detector sees it once.
        The last classifier is asked each time. If it keeps the default
        ``predict``, and its element the default ``predict_proba``, the
        probabilities it gave to predict are reused, so one call asks it once.
        If a custom element comes after it, the result can differ from
        :meth:`predict`. See :class:`BasePipeline`.

        :param instance: Instance to classify.
        :returns: One probability per class.
        :raises ValueError: If the pipeline has no classifier, overrides
            ``pass_forward_predict``, or the last classifier is inside an
            element or a nested pipeline that overrides it.
        """
        if not _kind(self).enter_predict:
            raise ValueError(
                "Cannot reach the last classifier: this pipeline overrides "
                "pass_forward_predict."
            )
        entry, asked = self._entry(instance)
        for i in range(len(entry.steps) - 1, -1, -1):
            step = entry.steps[i]
            if not _contains_classifier(step.element):
                continue
            if not _kind(step.element).built_in_predict:
                raise ValueError(
                    "Cannot reach the last classifier: it is inside "
                    f"{type(step.element).__name__}, which overrides "
                    "pass_forward_predict."
                )
            proba = asked.get(i)
            if proba is None:
                proba = step.element.predict_proba(step.instance)  # type: ignore[attr-defined]
            return proba
        raise ValueError("This pipeline has no classifier to predict with.")


class RegressorPipeline(BasePipeline, Regressor):
    """
    Regressor pipeline that (in addition to the functionality of BasePipeline) also acts as a regressor.
    """

    def add_regressor(self, regressor: Regressor):
        """Append a regressor to the pipeline.

        :param regressor: Regressor to append.
        :returns: This pipeline.
        """
        assert isinstance(regressor, Regressor), "Please provide a regressor object"
        return self.add_pipeline_element(RegressorPipelineElement(regressor))

    def train(self, instance: RegressionInstance):
        """Train the pipeline on a regression instance.

        If the pipeline predicted for this instance, the learners train on
        the instances they predicted for, and transformers do not transform it
        again, except after a custom element. See :class:`BasePipeline`.

        :param instance: Regression instance to train on.
        :returns: This pipeline.
        """
        self._train(instance)
        return self

    def predict(self, instance: Instance) -> TargetValue:
        """Predict the target value for an instance.

        :param instance: Instance to use for prediction.
        :returns: Predicted target value.
        """
        return self._predict(instance)
