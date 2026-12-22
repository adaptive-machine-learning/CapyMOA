from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import Any, Protocol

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

    def __str__(self):
        return f"PE({self.drift_detector!s})"


class BasePipeline(PipelineElement):
    """
    The base class for other types of pipelines. Supports transformers and drift detectors.
    """

    def __init__(
        self,
        pipeline_elements: list[PipelineElement] | None = None,
        schema: Schema | None = None,
        random_seed: int | None = None,
        validate_schema: bool = True,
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
        """
        self._input_schema = schema
        self._random_seed = resolve_seed(random_seed)
        self.validate_schema = validate_schema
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

    def _predict_proba_steps(
        self,
        instance: Instance,
        proba: LabelProbabilities | None,
        pred: Any,
        last: tuple[PipelineElement, Instance] | None,
    ) -> tuple[Instance, LabelProbabilities | None, Any, Any]:
        """Pass an instance through once, asking each classifier for probabilities.

        Nested pipelines are entered and drift detectors are skipped. Every
        other element, including a custom one, gets ``pass_forward_predict``
        with the prediction :meth:`pass_forward_predict` would give it, and
        the instance it returns moves on. ``last`` is the classifier whose
        prediction has not been asked for yet, with its instance: it is asked
        only if a custom element needs it.

        Returns the instance, the last classifier's probabilities (or
        ``proba`` if there is no classifier, or ``_HIDDEN`` if the last one is
        inside a pipeline that overrides ``pass_forward_predict``), the
        prediction and ``last``.
        """
        inst = instance
        for element in self.elements:
            if isinstance(element, ClassifierPipelineElement):
                proba = element.predict_proba(inst)
                last = (element, inst)
            elif isinstance(element, DriftDetectorPipelineElement):
                continue
            elif _enters_when_predicting(element):
                inst, proba, pred, last = element._predict_proba_steps(
                    inst, proba, pred, last
                )
            elif (
                type(element).pass_forward_predict
                is TransformerPipelineElement.pass_forward_predict
            ):
                # Passes the prediction through, so it is not needed yet.
                inst, pred = element.pass_forward_predict(inst, pred)
            else:
                if isinstance(element, BasePipeline) and _contains_classifier(element):
                    proba = _HIDDEN
                if last is not None:
                    _inst, pred = last[0].pass_forward_predict(last[1], pred)
                    last = None
                inst, pred = element.pass_forward_predict(inst, pred)
        return inst, proba, pred, last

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


def _enters_when_predicting(element: Any) -> bool:
    """Return whether ``element`` is a pipeline that predicts as usual.

    A pipeline subclass that overrides ``pass_forward_predict`` is treated as
    a custom element when predicting, so its own method is called. An
    override of ``pass_forward`` alone does not change how it predicts.
    """
    return (
        isinstance(element, BasePipeline)
        and type(element).pass_forward_predict is BasePipeline.pass_forward_predict
    )


def _contains_classifier(pipeline: BasePipeline) -> bool:
    """Return whether a classifier is anywhere inside ``pipeline``."""
    return any(
        isinstance(element, ClassifierPipelineElement)
        or (isinstance(element, BasePipeline) and _contains_classifier(element))
        for element in pipeline.elements
    )


#: Stands for the probabilities of a classifier inside a pipeline that
#: overrides ``pass_forward_predict``, which cannot be reached.
_HIDDEN: Any = object()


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

        :param instance: Labeled instance to train on.
        :returns: This pipeline.
        """
        self.pass_forward(instance)
        return self

    def predict(self, instance: Instance) -> LabelIndex | None:
        """Predict the class label for an instance.

        :param instance: Instance to classify.
        :returns: Predicted label, or ``None`` if the pipeline has no learner.
        """
        _inst, pred = self.pass_forward_predict(instance)
        return pred

    def predict_proba(self, instance: Instance) -> LabelProbabilities:
        """Return the class probabilities for an instance.

        The instance passes through the pipeline as in :meth:`predict`, and
        the last classifier in the pipeline gives the probabilities. A custom
        element gets ``pass_forward_predict`` with the prediction
        :meth:`predict` would give it.

        Drift detectors are not updated. Only :meth:`predict` updates them, so
        calling both for the same instance updates each detector once.

        :param instance: Instance to classify.
        :returns: One probability per class.
        :raises ValueError: If the pipeline has no classifier, or a nested
            pipeline that overrides ``pass_forward_predict`` contains one.
        """
        _inst, proba, _pred, _last = self._predict_proba_steps(
            instance, None, None, None
        )
        if proba is None:
            raise ValueError("This pipeline has no classifier to predict with.")
        if proba is _HIDDEN:
            raise ValueError(
                "Cannot reach the last classifier: it is inside a pipeline that "
                "overrides pass_forward_predict."
            )
        return proba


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

        :param instance: Regression instance to train on.
        :returns: This pipeline.
        """
        self.pass_forward(instance)
        return self

    def predict(self, instance: Instance) -> TargetValue:
        """Predict the target value for an instance.

        :param instance: Instance to use for prediction.
        :returns: Predicted target value.
        """
        instance, pred = self.pass_forward_predict(instance)
        return pred
