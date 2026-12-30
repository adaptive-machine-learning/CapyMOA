"""Tests for pipelines, pipeline elements, and schema propagation through them.

Before these, `src/capymoa/stream/preprocessing/` had no pytest coverage at all --
the only thing exercising it was `notebooks/common/pipelines.py`, which nbmake runs
without checking output. See adaptive-machine-learning/backlog#87 and #154.
"""

import re
from html.parser import HTMLParser
from unittest.mock import Mock

import numpy as np
import pytest
from jpype import JException
from moa.streams.filters import (
    AddNoiseFilter,
    HashingTrickFilter,
    NormalisationFilter,
    RandomProjectionFilter,
    RBFFilter,
    ReLUFilter,
    RemoveDiscreteAttributeFilter,
    ReplacingMissingValuesFilter,
    StandardisationFilter,
)

from capymoa.anomaly import HalfSpaceTrees
from capymoa.base import Classifier, Regressor
from capymoa.classifier import HoeffdingTree, OnlineBagging, evaluate_classifier
from capymoa.classifier.evaluate import ClassificationEvaluator
from capymoa.core import Instance, LabeledInstance, RegressionInstance
from capymoa.datasets import CovtypeTiny, ElectricityTiny, FriedTiny
from capymoa.drift.detectors import ADWIN
from capymoa.regressor import AdaptiveRandomForestRegressor
from capymoa.stream import Schema
from capymoa.stream.preprocessing import (
    BasePipeline,
    ClassifierPipeline,
    ClassifierPipelineElement,
    DriftDetectorPipelineElement,
    MOATransformer,
    RegressorPipeline,
    Transformer,
    TransformerPipelineElement,
)


@pytest.fixture
def elec():
    return ElectricityTiny()


def _normaliser(schema):
    return MOATransformer(schema=schema, moa_filter=NormalisationFilter())


def _hasher(schema, dimension):
    """A transformer that genuinely changes the feature set.

    The hashing trick is the only filter reachable from a CapyMOA pipeline that
    does: `SelectAttributesFilter` would be the natural choice but is not a
    `moa.streams.filters.StreamFilter`, so `FilteredQueueStream` rejects it.
    """
    return MOATransformer(
        schema=schema, moa_filter=HashingTrickFilter(), CLI=f"-d {dimension}"
    )


# ---------------------------------------------------------------- schema comparison


def test_schema_is_compatible_with_itself(elec):
    schema = elec.get_schema()
    assert schema.is_compatible_with(schema)
    assert schema.describe_difference(schema) == []


def test_schema_detects_incompatible_stream(elec):
    """A classification and a regression schema must not be interchangeable."""
    elec_schema = elec.get_schema()
    fried_schema = FriedTiny().get_schema()

    assert not elec_schema.is_compatible_with(fried_schema)
    differences = elec_schema.describe_difference(fried_schema)
    assert differences, "expected describe_difference to explain the mismatch"
    assert any("number of attributes" in d for d in differences)
    assert any("task" in d for d in differences)


def test_schema_compatibility_ignores_dataset_name(elec):
    """Two reads of the same dataset are interchangeable for a learner."""
    assert elec.get_schema().is_compatible_with(ElectricityTiny().get_schema())


# ---------------------------------------------------------------- element schemas


def test_transformer_element_reports_transformer_schema(elec):
    transformer = _normaliser(elec.get_schema())
    element = TransformerPipelineElement(transformer)
    assert element.get_schema() is transformer.get_schema()


def test_classifier_element_reports_learner_schema(elec):
    learner = OnlineBagging(schema=elec.get_schema(), ensemble_size=3)
    element = ClassifierPipelineElement(learner)
    assert element.get_schema() is elec.get_schema()


def test_drift_detector_element_has_no_schema():
    """A drift detector neither knows nor alters the schema."""
    element = DriftDetectorPipelineElement(ADWIN(), lambda instance, prediction: 0)
    assert element.get_schema() is None


# ---------------------------------------------------------------- pipeline schemas


def test_empty_pipeline_has_no_schema():
    assert BasePipeline().get_schema() is None


def test_pipeline_reports_last_known_schema(elec):
    transformer = _normaliser(elec.get_schema())
    pipeline = BasePipeline().add_transformer(transformer)
    assert pipeline.get_schema() is transformer.get_schema()


def test_drift_detector_does_not_hide_upstream_schema(elec):
    """An element without a schema must not mask the one before it."""
    transformer = _normaliser(elec.get_schema())
    pipeline = BasePipeline().add_transformer(transformer)
    pipeline.add_drift_detector(ADWIN(), lambda instance, prediction: 0)
    assert pipeline.get_schema() is transformer.get_schema()


def test_nested_pipeline_reports_inner_schema(elec):
    transformer = _normaliser(elec.get_schema())
    inner = BasePipeline().add_transformer(transformer)
    outer = BasePipeline().add_pipeline_element(inner)
    assert outer.get_schema() is transformer.get_schema()


def test_explicit_input_schema_is_used_for_an_empty_pipeline(elec):
    pipeline = BasePipeline(schema=elec.get_schema())
    assert pipeline.get_input_schema() is elec.get_schema()
    assert pipeline.get_schema() is elec.get_schema()


def test_declared_input_schema_validates_the_first_element(elec):
    """Declaring the input schema lets the very first element be checked too."""
    pipeline = BasePipeline(schema=FriedTiny().get_schema())
    with pytest.raises(ValueError, match="different schema"):
        pipeline.add_transformer(_normaliser(elec.get_schema()))


def test_input_and_output_schema_differ_across_a_reducing_transformer(elec):
    """The pipeline consumes 6 attributes and emits 3; both must be reported."""
    transformer = _hasher(elec.get_schema(), dimension=3)
    pipeline = BasePipeline().add_transformer(transformer)
    pipeline.pass_forward(elec.next_instance())

    assert pipeline.get_input_schema().get_num_attributes() == 6
    assert pipeline.get_schema().get_num_attributes() == 3


# ---------------------------------------------- learner interface conformance


def test_classifier_pipeline_satisfies_classifier_contract(elec):
    """`Classifier` declares `schema` and `random_seed`; a pipeline must have both.

    Before #154 a ClassifierPipeline raised AttributeError on `.schema`, because
    no `__init__` in the MRO ever called `Classifier.__init__`.
    """
    learner = OnlineBagging(schema=elec.get_schema(), ensemble_size=3)
    pipeline = ClassifierPipeline().add_classifier(learner)

    assert pipeline.schema is elec.get_schema()
    assert isinstance(pipeline.random_seed, int)


def test_regressor_pipeline_satisfies_regressor_contract():
    stream = FriedTiny()
    learner = AdaptiveRandomForestRegressor(schema=stream.get_schema(), ensemble_size=3)
    pipeline = RegressorPipeline().add_regressor(learner)

    assert pipeline.schema is stream.get_schema()
    assert isinstance(pipeline.random_seed, int)


def test_pipeline_schema_tracks_elements_added_later(elec):
    """`schema` is a property, so it must reflect elements added after construction."""
    pipeline = ClassifierPipeline()
    assert pipeline.schema is None
    pipeline.add_classifier(OnlineBagging(schema=elec.get_schema(), ensemble_size=3))
    assert pipeline.schema is elec.get_schema()


# ---------------------------------------------------------------- validation


def test_adding_incompatible_learner_raises(elec):
    """A learner built on a different stream must be rejected, not silently accepted."""
    pipeline = RegressorPipeline().add_transformer(_normaliser(elec.get_schema()))
    mismatched = AdaptiveRandomForestRegressor(
        schema=FriedTiny().get_schema(), ensemble_size=3
    )

    with pytest.raises(ValueError, match="different schema"):
        pipeline.add_regressor(mismatched)


def test_constructor_validates_its_elements_too(elec):
    """Elements passed to the constructor get the same check as appended ones."""
    with pytest.raises(ValueError, match="different schema"):
        BasePipeline(
            [
                TransformerPipelineElement(_normaliser(elec.get_schema())),
                ClassifierPipelineElement(
                    AdaptiveRandomForestRegressor(
                        schema=FriedTiny().get_schema(), ensemble_size=3
                    )
                ),
            ]
        )


def test_validation_can_be_disabled(elec):
    pipeline = RegressorPipeline(validate_schema=False)
    pipeline.add_transformer(_normaliser(elec.get_schema()))
    pipeline.add_regressor(
        AdaptiveRandomForestRegressor(schema=FriedTiny().get_schema(), ensemble_size=3)
    )
    assert len(pipeline.elements) == 2


def test_compatible_learner_is_accepted(elec):
    """Normalisation preserves the attribute set, so the learner still fits."""
    pipeline = ClassifierPipeline().add_transformer(_normaliser(elec.get_schema()))
    pipeline.add_classifier(OnlineBagging(schema=elec.get_schema(), ensemble_size=3))
    assert len(pipeline.elements) == 2


def test_anomaly_detector_is_still_rejected_as_a_classifier(elec):
    """Anomaly support is workstream 2 of #154; until then the guard must hold."""
    detector = HalfSpaceTrees(schema=elec.get_schema())
    with pytest.raises(AssertionError):
        ClassifierPipeline().add_classifier(detector)


# ---------------------------------------------------- transformers and feature sets


def test_transformer_output_schema_for_feature_preserving_filter(elec):
    transformer = _normaliser(elec.get_schema())
    assert transformer.get_schema().is_compatible_with(elec.get_schema())
    assert transformer.get_input_schema() is elec.get_schema()


def test_transformer_reports_reduced_feature_set(elec):
    """A filter that changes the feature set must report the *new* output schema.

    This is the case the pipeline could not express before #154: get_schema()
    returned the input schema, so the next element was told 6 attributes while
    the transformer actually emitted 3.
    """
    in_schema = elec.get_schema()
    transformer = _hasher(in_schema, dimension=3)
    transformed = transformer.transform_instance(elec.next_instance())

    assert len(transformed.x) == 3, "the filter really does emit 3 features"
    assert transformer.get_input_schema().get_num_attributes() == 6
    assert transformer.get_schema().get_num_attributes() == 3
    assert not transformer.get_schema().is_compatible_with(in_schema)


def test_chained_transformers_report_final_schema(elec):
    first = _normaliser(elec.get_schema())
    second = MOATransformer(schema=first.get_schema(), moa_filter=AddNoiseFilter())
    pipeline = BasePipeline().add_transformer(first).add_transformer(second)
    assert pipeline.get_schema() is second.get_schema()


# ---------------------------------------------------------------- behaviour


def test_str_has_no_trailing_separator(elec):
    pipeline = ClassifierPipeline()
    pipeline.add_transformer(_normaliser(elec.get_schema()))
    pipeline.add_classifier(OnlineBagging(schema=elec.get_schema(), ensemble_size=3))

    rendered = str(pipeline)
    assert not rendered.endswith(" | ")
    assert rendered.count(" | ") == 1


def test_elements_are_applied_in_order(elec):
    """pass_forward must transform before it trains, not after."""
    seen = []

    class Recorder(TransformerPipelineElement):
        def pass_forward(self, instance):
            seen.append("transform")
            return instance

    class Trainer(ClassifierPipelineElement):
        def pass_forward(self, instance):
            seen.append("train")
            return instance

    pipeline = BasePipeline(
        [
            Recorder(_normaliser(elec.get_schema())),
            Trainer(
                OnlineBagging(schema=elec.get_schema(), ensemble_size=3, random_seed=1)
            ),
        ]
    )
    pipeline.pass_forward(elec.next_instance())
    assert seen == ["transform", "train"]


def test_pipeline_matches_equivalent_manual_loop(elec):
    """A ClassifierPipeline must score exactly as the hand-written loop it replaces."""
    stream_a = ElectricityTiny()
    learner = OnlineBagging(
        schema=stream_a.get_schema(), ensemble_size=3, random_seed=1
    )
    evaluator = ClassificationEvaluator(schema=stream_a.get_schema())
    while stream_a.has_more_instances():
        instance = stream_a.next_instance()
        evaluator.update(instance.y_index, learner.predict(instance))
        learner.train(instance)
    expected = evaluator.accuracy()

    stream_b = ElectricityTiny()
    pipeline = ClassifierPipeline().add_classifier(
        OnlineBagging(schema=stream_b.get_schema(), ensemble_size=3, random_seed=1)
    )
    results = evaluate_classifier(stream_b, pipeline, optimise=False)

    assert results["cumulative"]["accuracy"] == pytest.approx(expected)


def test_transformer_pipeline_matches_equivalent_manual_loop():
    """A pipeline with a transformer must score as the hand-written loop it replaces.

    Guards the schema swap in MOATransformer.transform_instance: adopting the
    derived output schema must not change the instances the learner sees.
    """
    stream_a = ElectricityTiny()
    transformer_a = _normaliser(stream_a.get_schema())
    learner_a = OnlineBagging(
        schema=transformer_a.get_schema(), ensemble_size=3, random_seed=1
    )
    evaluator = ClassificationEvaluator(schema=stream_a.get_schema())
    while stream_a.has_more_instances():
        instance = stream_a.next_instance()
        transformed = transformer_a.transform_instance(instance)
        evaluator.update(instance.y_index, learner_a.predict(transformed))
        learner_a.train(transformed)
    expected = evaluator.accuracy()

    stream_b = ElectricityTiny()
    transformer_b = _normaliser(stream_b.get_schema())
    pipeline = (
        ClassifierPipeline()
        .add_transformer(transformer_b)
        .add_classifier(
            OnlineBagging(
                schema=transformer_b.get_schema(), ensemble_size=3, random_seed=1
            )
        )
    )
    results = evaluate_classifier(stream_b, pipeline, optimise=False)

    assert results["cumulative"]["accuracy"] == pytest.approx(expected)


# ------------------------------------------------------------------ predict_proba


class _CountingMonitor:
    """A drift detector input function that counts its calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self, instance, prediction):
        self.calls += 1
        return 0.0


def test_predict_proba_matches_the_classifier_on_transformed_instances():
    """The pipeline gives what its classifier gives on the transformed instance."""
    stream_a = ElectricityTiny()
    transformer_a = _normaliser(stream_a.get_schema())
    learner_a = HoeffdingTree(transformer_a.get_schema())
    expected = []
    for _ in range(300):
        transformed = transformer_a.transform_instance(stream_a.next_instance())
        expected.append(learner_a.predict_proba(transformed))
        learner_a.train(transformed)

    stream_b = ElectricityTiny()
    transformer_b = _normaliser(stream_b.get_schema())
    pipeline = (
        ClassifierPipeline()
        .add_transformer(transformer_b)
        .add_classifier(HoeffdingTree(transformer_b.get_schema()))
    )
    for want in expected:
        instance = stream_b.next_instance()
        np.testing.assert_array_equal(pipeline.predict_proba(instance), want)
        pipeline.train(instance)


def test_predict_proba_agrees_with_predict(elec):
    pipeline = (
        ClassifierPipeline()
        .add_transformer(_normaliser(elec.get_schema()))
        .add_classifier(HoeffdingTree(elec.get_schema()))
    )
    for _ in range(300):
        instance = elec.next_instance()
        assert pipeline.predict(instance) == int(
            np.argmax(pipeline.predict_proba(instance))
        )
        pipeline.train(instance)


def test_predict_and_predict_proba_update_drift_detectors_once(elec):
    monitor = _CountingMonitor()
    pipeline = (
        ClassifierPipeline()
        .add_classifier(HoeffdingTree(elec.get_schema()))
        .add_drift_detector(ADWIN(), monitor)
    )
    instance = elec.next_instance()
    pipeline.predict_proba(instance)
    pipeline.predict(instance)
    pipeline.predict(instance)
    assert monitor.calls == 1
    pipeline.train(instance)
    assert monitor.calls == 1
    pipeline.predict(elec.next_instance())
    assert monitor.calls == 2


def test_predict_proba_through_a_nested_preprocessing_pipeline(elec):
    monitor = _CountingMonitor()
    preprocessing = (
        BasePipeline()
        .add_transformer(_normaliser(elec.get_schema()))
        .add_drift_detector(ADWIN(), monitor)
    )
    nested = (
        ClassifierPipeline()
        .add_pipeline_element(preprocessing)
        .add_classifier(HoeffdingTree(elec.get_schema()))
    )
    flat = (
        ClassifierPipeline()
        .add_transformer(_normaliser(elec.get_schema()))
        .add_classifier(HoeffdingTree(elec.get_schema()))
    )
    for _ in range(300):
        instance = elec.next_instance()
        np.testing.assert_array_equal(
            nested.predict_proba(instance), flat.predict_proba(instance)
        )
        nested.train(instance)
        flat.train(instance)
    assert monitor.calls == 300


class _CountingShift(Transformer):
    """Adds its call count to every feature, so a second call shows."""

    def __init__(self, schema):
        self.schema = schema
        self.calls = 0

    def transform_instance(self, instance):
        self.calls += 1
        return LabeledInstance.from_array(
            self.schema, instance.x + self.calls, instance.y_index
        )

    def get_schema(self):
        return self.schema

    def restart(self):
        self.calls = 0


class _RecordingClassifier(Classifier):
    """Predicts the last label it trained on, 0 at first, and records features."""

    def __init__(self, schema):
        super().__init__(schema=schema)
        self.seen = []
        self.trained = []
        self.label = 0

    def train(self, instance):
        self.trained.append(tuple(instance.x))
        self.label = instance.y_index

    def predict(self, instance):
        self.seen.append(tuple(instance.x))
        return self.label

    def predict_proba(self, instance):
        self.seen.append(tuple(instance.x))
        return np.eye(self.schema.get_num_classes())[self.label]

    def __str__(self):
        return "RecordingClassifier"


def test_predict_proba_transforms_once_through_a_nested_classifier_pipeline(elec):
    schema = elec.get_schema()
    shift = _CountingShift(schema)
    inner_classifier = _RecordingClassifier(schema)
    outer_classifier = _RecordingClassifier(schema)
    inner = ClassifierPipeline().add_transformer(shift).add_classifier(inner_classifier)
    pipeline = ClassifierPipeline([inner]).add_classifier(outer_classifier)
    instance = elec.next_instance()
    pipeline.predict_proba(instance)
    assert shift.calls == 1
    expected = {tuple(instance.x + 1)}
    assert set(outer_classifier.seen) == set(inner_classifier.seen) == expected


def test_predict_proba_finds_a_classifier_inside_a_nested_base_pipeline(elec):
    pipeline = ClassifierPipeline(
        [BasePipeline([ClassifierPipelineElement(HoeffdingTree(elec.get_schema()))])]
    )
    for _ in range(100):
        instance = elec.next_instance()
        assert pipeline.predict(instance) == int(
            np.argmax(pipeline.predict_proba(instance))
        )
        pipeline.train(instance)


class _AddToFirstFeature:
    """A custom element that adds ``amount`` to the first feature when predicting."""

    def __init__(self, schema, amount):
        self.schema = schema
        self.amount = amount

    def _shifted(self, instance):
        x = instance.x.copy()
        x[0] += self.amount
        return LabeledInstance.from_array(self.schema, x, instance.y_index)

    def pass_forward(self, instance):
        return self._shifted(instance)

    def pass_forward_predict(self, instance, prediction=None):
        return self._shifted(instance), prediction

    def get_schema(self):
        return self.schema

    def get_input_schema(self):
        return self.schema


class _Identity(Transformer):
    """Returns every instance unchanged."""

    def __init__(self, schema):
        self.schema = schema

    def transform_instance(self, instance):
        return instance

    def get_schema(self):
        return self.schema

    def restart(self):
        pass


class _ShiftWhenPredicting(TransformerPipelineElement):
    """A subclass that changes the instance before the wrapped transformer."""

    def pass_forward_predict(self, instance, prediction=None):
        x = instance.x.copy()
        x[0] += 100
        moved = LabeledInstance.from_array(instance.schema, x, instance.y_index)
        return super().pass_forward_predict(moved, prediction)


@pytest.mark.parametrize("subclass", [False, True])
def test_predict_proba_passes_through_custom_elements(elec, subclass):
    schema = elec.get_schema()
    if subclass:
        step = _ShiftWhenPredicting(_Identity(schema))
    else:
        step = _AddToFirstFeature(schema, 100)
    classifier = _RecordingClassifier(schema)
    pipeline = ClassifierPipeline([step]).add_classifier(classifier)
    instance = elec.next_instance()
    pipeline.predict(instance)
    pipeline.predict_proba(instance)
    by_predict, by_proba = classifier.seen
    assert by_predict[0] == by_proba[0] == instance.x[0] + 100


def test_predict_proba_passes_through_a_custom_element_in_a_nested_pipeline(elec):
    schema = elec.get_schema()
    inner = BasePipeline().add_pipeline_element(_AddToFirstFeature(schema, 100))
    classifier = _RecordingClassifier(schema)
    pipeline = ClassifierPipeline([inner]).add_classifier(classifier)
    instance = elec.next_instance()
    pipeline.predict_proba(instance)
    assert [seen[0] for seen in classifier.seen] == [instance.x[0] + 100] * 2


class _FixedClassifier(Classifier):
    """Always predicts ``label``, with all the probability on it."""

    def __init__(self, schema, label):
        super().__init__(schema=schema)
        self.label = label

    def train(self, instance):
        pass

    def predict(self, instance):
        return self.label

    def predict_proba(self, instance):
        return np.eye(self.schema.get_num_classes())[self.label]

    def __str__(self):
        return f"FixedClassifier({self.label})"


class _TrainingOverride(ClassifierPipeline):
    """A pipeline subclass that overrides only how it trains."""

    def pass_forward(self, instance):
        return super().pass_forward(instance)


class _PredictingOverride(ClassifierPipeline):
    """A pipeline subclass that overrides how it predicts."""

    def pass_forward_predict(self, instance, prediction=None):
        return super().pass_forward_predict(instance, prediction)


@pytest.mark.parametrize("classifier_before", [False, True])
def test_predict_proba_enters_a_nested_pipeline_that_overrides_only_training(
    elec, classifier_before
):
    schema = elec.get_schema()
    monitor = _CountingMonitor()
    inner = (
        _TrainingOverride()
        .add_classifier(_FixedClassifier(schema, 1))
        .add_drift_detector(ADWIN(), monitor)
    )
    pipeline = ClassifierPipeline()
    if classifier_before:
        pipeline.add_classifier(_FixedClassifier(schema, 0))
    pipeline.add_pipeline_element(inner)
    instance = elec.next_instance()
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [0, 1])
    assert pipeline.predict(instance) == 1
    # The nested detector saw the instance once.
    assert monitor.calls == 1


def test_predict_proba_raises_when_the_last_classifier_is_hidden(elec):
    schema = elec.get_schema()
    hidden = _PredictingOverride().add_classifier(_FixedClassifier(schema, 1))
    pipeline = (
        ClassifierPipeline()
        .add_classifier(_FixedClassifier(schema, 0))
        .add_pipeline_element(hidden)
    )
    with pytest.raises(ValueError, match="inside _PredictingOverride"):
        pipeline.predict_proba(elec.next_instance())
    # A classifier after it gives the probabilities.
    pipeline.add_classifier(_FixedClassifier(schema, 1))
    np.testing.assert_array_equal(pipeline.predict_proba(elec.next_instance()), [0, 1])


class _ShiftClassifierElement(ClassifierPipelineElement):
    """A classifier element that adds 100 to the instance it passes on."""

    def pass_forward_predict(self, instance, prediction=None):
        instance, prediction = super().pass_forward_predict(instance, prediction)
        x = instance.x.copy()
        x[0] += 100
        moved = LabeledInstance.from_array(instance.schema, x, instance.y_index)
        return moved, prediction


class _ShiftWhenPredictedOne:
    """A custom element that adds 100 to the first feature if the prediction is 1."""

    def __init__(self, schema):
        self.schema = schema
        self.predictions = []

    def pass_forward(self, instance):
        return instance

    def pass_forward_predict(self, instance, prediction=None):
        self.predictions.append(prediction)
        if prediction != 1:
            return instance, prediction
        x = instance.x.copy()
        x[0] += 100
        return LabeledInstance.from_array(self.schema, x, instance.y_index), prediction

    def get_schema(self):
        return self.schema

    def get_input_schema(self):
        return self.schema


class _AboveFifty(_FixedClassifier):
    """Predicts 1 if the first feature is above 50."""

    def __init__(self, schema):
        super().__init__(schema, 0)

    def predict(self, instance):
        return int(instance.x[0] > 50)

    def predict_proba(self, instance):
        return np.eye(self.schema.get_num_classes())[self.predict(instance)]


def test_predict_proba_uses_what_a_classifier_element_passes_on(elec):
    schema = elec.get_schema()
    pipeline = ClassifierPipeline(
        [_ShiftClassifierElement(_FixedClassifier(schema, 0))]
    ).add_classifier(_AboveFifty(schema))
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 1
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [0, 1])


@pytest.mark.parametrize("classifier_before", [False, True])
def test_predict_proba_rejects_a_classifier_element_that_overrides_predicting(
    elec, classifier_before
):
    """Its classifier may have predicted for a different instance."""
    schema = elec.get_schema()
    pipeline = ClassifierPipeline()
    if classifier_before:
        pipeline.add_classifier(_FixedClassifier(schema, 1))
    pipeline.add_pipeline_element(_ShiftClassifierElement(_AboveFifty(schema)))
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 0
    with pytest.raises(ValueError, match="inside _ShiftClassifierElement"):
        pipeline.predict_proba(instance)


def test_predict_proba_gives_a_custom_element_the_prediction(elec):
    schema = elec.get_schema()
    step = _ShiftWhenPredictedOne(schema)
    pipeline = (
        ClassifierPipeline()
        .add_classifier(_FixedClassifier(schema, 1))
        .add_pipeline_element(step)
        .add_classifier(_AboveFifty(schema))
    )
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 1
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [0, 1])
    # The instance is processed once, so the custom element is called once.
    assert step.predictions == [1]


class _CountsPredictions:
    """A custom element that records the predictions it is given."""

    def __init__(self, schema):
        self.schema = schema
        self.predictions = []

    def pass_forward(self, instance):
        return instance

    def pass_forward_predict(self, instance, prediction=None):
        self.predictions.append(prediction)
        return instance, prediction

    def get_schema(self):
        return self.schema

    def get_input_schema(self):
        return self.schema


def test_predict_proba_processes_elements_after_the_last_classifier_once(elec):
    schema = elec.get_schema()
    step = _CountsPredictions(schema)
    monitor = _CountingMonitor()
    hidden_detector = _PredictingOverride().add_drift_detector(ADWIN(), monitor)
    pipeline = (
        ClassifierPipeline()
        .add_classifier(_FixedClassifier(schema, 1))
        .add_pipeline_element(step)
        .add_pipeline_element(hidden_detector)
    )
    instance = elec.next_instance()
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [0, 1])
    assert (step.predictions, monitor.calls) == ([1], 1)
    assert pipeline.predict(instance) == 1
    assert (step.predictions, monitor.calls) == ([1], 1)


def test_predict_proba_rejects_a_pipeline_that_overrides_predicting(elec):
    schema = elec.get_schema()
    pipeline = _PredictingOverride().add_classifier(_FixedClassifier(schema, 1))
    with pytest.raises(ValueError, match="overrides pass_forward_predict"):
        pipeline.predict_proba(elec.next_instance())
    trains_its_own_way = _TrainingOverride().add_classifier(_FixedClassifier(schema, 1))
    np.testing.assert_array_equal(
        trains_its_own_way.predict_proba(elec.next_instance()), [0, 1]
    )


def test_predict_proba_without_a_classifier_raises(elec):
    pipeline = ClassifierPipeline().add_transformer(_normaliser(elec.get_schema()))
    with pytest.raises(ValueError, match="no classifier"):
        pipeline.predict_proba(elec.next_instance())


# ------------------------------------------------------------ once per instance


def _label(instance):
    if isinstance(instance, LabeledInstance):
        return instance.y_index
    if isinstance(instance, RegressionInstance):
        return instance.y_value
    return None


class _RecordingTransformer(Transformer):
    """A transformer that returns its input and records what it is asked to do."""

    def __init__(self, schema):
        self.schema = schema
        self.transformed = []
        self.trained = []

    def transform_instance(self, instance):
        self.transformed.append(tuple(instance.x))
        return instance

    def train(self, instance):
        self.trained.append((tuple(instance.x), _label(instance)))

    def get_schema(self):
        return self.schema

    def restart(self):
        pass


def test_test_then_train_transforms_each_instance_once(elec):
    recorder = _RecordingTransformer(elec.get_schema())
    pipeline = (
        ClassifierPipeline()
        .add_transformer(recorder)
        .add_classifier(HoeffdingTree(elec.get_schema()))
    )
    for _ in range(50):
        instance = elec.next_instance()
        pipeline.predict(instance)
        pipeline.predict_proba(instance)
        pipeline.predict(instance)
        pipeline.train(instance)
    assert len(recorder.transformed) == 50
    assert len(recorder.trained) == 50


def test_training_without_predicting_transforms_once(elec):
    recorder = _RecordingTransformer(elec.get_schema())
    pipeline = (
        ClassifierPipeline()
        .add_transformer(recorder)
        .add_classifier(HoeffdingTree(elec.get_schema()))
    )
    for _ in range(50):
        pipeline.train(elec.next_instance())
    assert len(recorder.transformed) == 50
    assert len(recorder.trained) == 50


def test_a_label_on_a_new_object_reuses_the_work_done_to_predict(elec):
    """The label arrives later, on a different object with the same features."""
    schema = elec.get_schema()
    first = _RecordingTransformer(schema)
    second = _RecordingTransformer(schema)
    pipeline = (
        ClassifierPipeline()
        .add_transformer(first)
        .add_transformer(second)
        .add_classifier(HoeffdingTree(schema))
    )
    instance = elec.next_instance()
    pipeline.predict(Instance.from_array(schema, instance.x))
    pipeline.train(LabeledInstance.from_array(schema, instance.x, instance.y_index))

    x = tuple(instance.x)
    assert first.transformed == [x]
    assert second.transformed == [x]
    # The second transformer got the stored, unlabeled instance, labeled now.
    assert first.trained == [(x, instance.y_index)]
    assert second.trained == [(x, instance.y_index)]


def test_delayed_labels_match_a_manual_loop():
    """Predict for a batch, then train on it, with the labels on new objects.

    The filter must transform each instance once, when the pipeline predicts,
    and the learner must train on that transformed instance.
    """
    batch_size = 10
    stream_a = ElectricityTiny()
    transformer_a = _normaliser(stream_a.get_schema())
    learner_a = HoeffdingTree(transformer_a.get_schema())
    expected = []
    while stream_a.has_more_instances():
        batch = [stream_a.next_instance() for _ in range(batch_size)]
        transformed = [transformer_a.transform_instance(inst) for inst in batch]
        expected.extend(learner_a.predict(inst) for inst in transformed)
        for inst in transformed:
            learner_a.train(inst)

    stream_b = ElectricityTiny()
    schema = stream_b.get_schema()
    transformer_b = _normaliser(schema)
    pipeline = (
        ClassifierPipeline()
        .add_transformer(transformer_b)
        .add_classifier(HoeffdingTree(transformer_b.get_schema()))
    )
    predicted = []
    while stream_b.has_more_instances():
        batch = [stream_b.next_instance() for _ in range(batch_size)]
        predicted.extend(
            pipeline.predict(Instance.from_array(schema, inst.x)) for inst in batch
        )
        for inst in batch:
            pipeline.train(LabeledInstance.from_array(schema, inst.x, inst.y_index))

    assert predicted == expected


def test_a_regressor_pipeline_reuses_the_work_done_to_predict():
    stream = FriedTiny()
    schema = stream.get_schema()
    first = _RecordingTransformer(schema)
    second = _RecordingTransformer(schema)
    pipeline = (
        RegressorPipeline()
        .add_transformer(first)
        .add_transformer(second)
        .add_regressor(AdaptiveRandomForestRegressor(schema))
    )
    instance = stream.next_instance()
    pipeline.predict(Instance.from_array(schema, instance.x))
    pipeline.train(RegressionInstance.from_array(schema, instance.x, instance.y_value))

    x = tuple(instance.x)
    assert second.transformed == [x]
    assert second.trained == [(x, instance.y_value)]


def test_a_nested_pipeline_transforms_each_instance_once(elec):
    recorder = _RecordingTransformer(elec.get_schema())
    pipeline = (
        ClassifierPipeline()
        .add_pipeline_element(BasePipeline().add_transformer(recorder))
        .add_classifier(HoeffdingTree(elec.get_schema()))
    )
    for _ in range(20):
        instance = elec.next_instance()
        pipeline.predict(instance)
        pipeline.train(instance)
    assert len(recorder.transformed) == 20
    assert len(recorder.trained) == 20


def test_the_oldest_waiting_instance_is_forgotten_beyond_max_pending(elec):
    recorder = _RecordingTransformer(elec.get_schema())
    pipeline = ClassifierPipeline(max_pending=2).add_transformer(recorder)
    a, b, c = (elec.next_instance() for _ in range(3))
    for instance in (a, b, c):
        pipeline.predict(instance)
    for instance in (a, b, c):
        pipeline.train(instance)
    # a was forgotten when c arrived, so it is processed again as new.
    assert recorder.transformed == [tuple(i.x) for i in (a, b, c, a)]


def test_adding_an_element_forgets_waiting_instances(elec):
    recorder = _RecordingTransformer(elec.get_schema())
    pipeline = ClassifierPipeline().add_transformer(recorder)
    instance = elec.next_instance()
    pipeline.predict(instance)
    pipeline.add_classifier(HoeffdingTree(elec.get_schema()))
    pipeline.train(instance)
    assert len(recorder.transformed) == 2


class _Shift(Transformer):
    """Adds a constant to every feature."""

    def __init__(self, schema, amount):
        self.schema = schema
        self.amount = amount
        self.calls = 0

    def transform_instance(self, instance):
        self.calls += 1
        return LabeledInstance.from_array(
            self.schema, instance.x + self.amount, instance.y_index
        )

    def get_schema(self):
        return self.schema

    def restart(self):
        pass


def test_a_step_added_to_a_nested_pipeline_while_waiting_is_not_skipped(elec):
    schema = elec.get_schema()
    inner = BasePipeline().add_transformer(_Shift(schema, 10))
    classifier = _RecordingClassifier(schema)
    pipeline = ClassifierPipeline([inner]).add_classifier(classifier)
    instance = elec.next_instance()
    pipeline.predict(instance)
    added = _Shift(schema, 100)
    inner.add_transformer(added)
    pipeline.train(instance)
    assert added.calls == 1
    assert classifier.trained == [tuple(instance.x + 110)]


def test_a_feature_changing_step_added_while_waiting_is_not_skipped(elec):
    schema = elec.get_schema()
    inner = BasePipeline().add_transformer(_Shift(schema, 10))
    classifier = _RecordingClassifier(schema)
    pipeline = ClassifierPipeline([inner]).add_classifier(classifier)
    instance = elec.next_instance()
    pipeline.predict(instance)
    inner.add_transformer(_hasher(schema, 3))
    pipeline.train(instance)
    # The hashing filter ran, so the classifier trained on 3 features, not 6.
    assert len(classifier.trained) == 1
    assert len(classifier.trained[0]) == 3


def test_a_step_added_to_the_last_nested_pipeline_while_waiting_runs(elec):
    schema = elec.get_schema()
    last = BasePipeline()
    pipeline = (
        ClassifierPipeline()
        .add_classifier(_RecordingClassifier(schema))
        .add_pipeline_element(last)
    )
    instance = elec.next_instance()
    pipeline.predict(instance)
    added = _RecordingTransformer(schema)
    last.add_transformer(added)
    pipeline.train(instance)
    assert len(added.transformed) == 1
    assert len(added.trained) == 1


class _AugmentWhenTraining:
    """A custom element that changes instances only when the pipeline trains."""

    def __init__(self, schema):
        self.schema = schema

    def pass_forward_predict(self, instance, prediction=None):
        return instance, prediction

    def pass_forward(self, instance):
        return LabeledInstance.from_array(
            self.schema, instance.x + 100, instance.y_index
        )

    def get_schema(self):
        return self.schema

    def get_input_schema(self):
        return self.schema

    def __str__(self):
        return "AugmentWhenTraining"


def test_a_custom_element_keeps_what_it_returns_when_training(elec):
    schema = elec.get_schema()
    classifier = _RecordingClassifier(schema)
    recorder = _RecordingTransformer(schema)
    pipeline = (
        ClassifierPipeline()
        .add_pipeline_element(_AugmentWhenTraining(schema))
        .add_transformer(recorder)
        .add_classifier(classifier)
    )
    predicted, unpredicted = elec.next_instance(), elec.next_instance()
    pipeline.predict(predicted)
    pipeline.train(predicted)
    pipeline.train(unpredicted)
    # With or without a prediction first, the classifier gets what the custom
    # element returned, and the transformer after it sees that too.
    assert classifier.trained == [
        tuple(predicted.x + 100),
        tuple(unpredicted.x + 100),
    ]
    assert recorder.trained == [
        (tuple(predicted.x + 100), predicted.y_index),
        (tuple(unpredicted.x + 100), unpredicted.y_index),
    ]


def test_predictions_for_a_waiting_instance_follow_the_learner(elec):
    """predict and predict_proba agree while the learner trains on others."""
    schema = elec.get_schema()
    monitor = _CountingMonitor()
    pipeline = (
        ClassifierPipeline()
        .add_classifier(_RecordingClassifier(schema))
        .add_drift_detector(ADWIN(), monitor)
    )
    waiting = elec.next_instance()
    assert pipeline.predict(waiting) == 0
    np.testing.assert_array_equal(pipeline.predict_proba(waiting), [1, 0])

    pipeline.train(LabeledInstance.from_array(schema, elec.next_instance().x, 1))
    assert pipeline.predict(waiting) == 1
    np.testing.assert_array_equal(pipeline.predict_proba(waiting), [0, 1])
    # The detector saw the waiting instance once. Training without a
    # prediction does not update it.
    assert monitor.calls == 1


class _AugmentBeforeTransforming(TransformerPipelineElement):
    """A subclass that adds 100 before the wrapped transformer, when training."""

    def pass_forward(self, instance):
        moved = LabeledInstance.from_array(
            instance.schema, instance.x + 100, instance.y_index
        )
        return super().pass_forward(moved)


def test_a_subclass_of_a_built_in_element_keeps_its_override(elec):
    schema = elec.get_schema()
    classifier = _RecordingClassifier(schema)
    pipeline = ClassifierPipeline(
        [_AugmentBeforeTransforming(_Shift(schema, 1))]
    ).add_classifier(classifier)
    unpredicted, predicted = elec.next_instance(), elec.next_instance()
    pipeline.train(unpredicted)
    pipeline.predict(predicted)
    pipeline.train(predicted)
    # With or without a prediction first, the override ran.
    assert classifier.trained == [
        tuple(unpredicted.x + 101),
        tuple(predicted.x + 101),
    ]


@pytest.mark.parametrize(
    "make",
    [
        lambda schema: _ShiftWhenPredicting(_Identity(schema)),
        lambda schema: _ShiftClassifierElement(_FixedClassifier(schema, 0)),
    ],
    ids=["transformer", "classifier"],
)
def test_an_element_that_overrides_only_predicting_trains_as_usual(elec, make):
    schema = elec.get_schema()
    classifier = _RecordingClassifier(schema)
    pipeline = ClassifierPipeline([make(schema)]).add_classifier(classifier)
    predicted, unpredicted = elec.next_instance(), elec.next_instance()
    pipeline.predict(predicted)
    pipeline.train(predicted)
    pipeline.train(unpredicted)
    assert classifier.seen == [tuple(_shifted(predicted).x)]
    # With or without a prediction first, the shift is only for predicting.
    assert classifier.trained == [tuple(predicted.x), tuple(unpredicted.x)]


class _ShiftingPipeline(BasePipeline):
    """A subclass of BasePipeline that adds 100 before its elements."""

    def pass_forward(self, instance):
        return super().pass_forward(self._moved(instance))

    def pass_forward_predict(self, instance, prediction=None):
        return super().pass_forward_predict(self._moved(instance), prediction)

    @staticmethod
    def _moved(instance):
        return LabeledInstance.from_array(
            instance.schema, instance.x + 100, instance.y_index
        )


def test_a_subclass_of_base_pipeline_keeps_its_override(elec):
    schema = elec.get_schema()
    classifier = _RecordingClassifier(schema)
    inner = _ShiftingPipeline().add_transformer(_Shift(schema, 1))
    pipeline = ClassifierPipeline([inner]).add_classifier(classifier)
    instance = elec.next_instance()
    pipeline.predict(instance)
    pipeline.predict_proba(instance)
    pipeline.train(instance)
    assert classifier.seen == [tuple(instance.x + 101)] * 2
    assert classifier.trained == [tuple(instance.x + 101)]


def test_predicting_again_uses_a_step_added_to_a_nested_pipeline(elec):
    schema = elec.get_schema()
    inner = BasePipeline().add_transformer(_Shift(schema, 1))
    classifier = _RecordingClassifier(schema)
    pipeline = ClassifierPipeline([inner]).add_classifier(classifier)
    instance = elec.next_instance()
    pipeline.predict(instance)
    added = _Shift(schema, 100)
    inner.add_transformer(added)
    pipeline.predict(instance)
    pipeline.predict_proba(instance)
    pipeline.train(instance)
    # The added step transformed the waiting instance once, and every call
    # after it was added used it.
    assert added.calls == 1
    assert classifier.seen[1:] == [tuple(instance.x + 101)] * 2
    assert classifier.trained == [tuple(instance.x + 101)]


@pytest.mark.parametrize("change", ["add", "replace"])
@pytest.mark.parametrize("deeper", [False, True])
def test_predicting_again_sees_a_change_inside_a_pipeline_that_overrides_predicting(
    elec, change, deeper
):
    schema = elec.get_schema()
    inner = BasePipeline([ClassifierPipelineElement(_FixedClassifier(schema, 0))])
    override = _PredictingOverride([inner])
    pipeline = ClassifierPipeline([override])
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 0
    changed = inner if deeper else override
    new = ClassifierPipelineElement(_FixedClassifier(schema, 1))
    if change == "add":
        changed.add_pipeline_element(new)
    else:
        changed.elements[-1] = new
    assert pipeline.predict(instance) == 1


def test_predicting_again_asks_a_learner_that_replaced_another(elec):
    schema = elec.get_schema()
    shift = _Shift(schema, 1)
    pipeline = (
        ClassifierPipeline()
        .add_transformer(shift)
        .add_classifier(_FixedClassifier(schema, 0))
    )
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 0
    pipeline.elements[-1] = ClassifierPipelineElement(_FixedClassifier(schema, 1))
    assert pipeline.predict(instance) == 1
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [0, 1])
    # The step before the learner is kept.
    assert shift.calls == 1


def test_a_classifier_added_to_an_empty_nested_pipeline_answers_for_waiting_instances(
    elec,
):
    schema = elec.get_schema()
    inner = BasePipeline()
    pipeline = ClassifierPipeline([inner])
    instance = elec.next_instance()
    assert pipeline.predict(instance) is None
    inner.add_pipeline_element(ClassifierPipelineElement(_RecordingClassifier(schema)))
    assert pipeline.predict(instance) == 0
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [1, 0])


class _PassThrough:
    """A custom element that changes nothing."""

    def __init__(self, schema):
        self.schema = schema

    def pass_forward_predict(self, instance, prediction=None):
        return instance, prediction

    def pass_forward(self, instance):
        return instance

    def get_schema(self):
        return self.schema

    def get_input_schema(self):
        return self.schema


def test_after_a_custom_element_after_the_learner_only_predict_keeps_its_answer(elec):
    """Documented exception: predict and predict_proba can disagree."""
    schema = elec.get_schema()
    pipeline = (
        ClassifierPipeline()
        .add_classifier(_RecordingClassifier(schema))
        .add_pipeline_element(_PassThrough(schema))
    )
    waiting = elec.next_instance()
    assert pipeline.predict(waiting) == 0
    pipeline.train(LabeledInstance.from_array(schema, elec.next_instance().x, 1))
    assert pipeline.predict(waiting) == 0
    np.testing.assert_array_equal(pipeline.predict_proba(waiting), [0, 1])


def test_steps_after_a_custom_element_see_a_predicted_instance_again(elec):
    """Documented exception: after a custom element, training starts over."""
    schema = elec.get_schema()
    recorder = _RecordingTransformer(schema)
    pipeline = (
        ClassifierPipeline()
        .add_pipeline_element(_PassThrough(schema))
        .add_transformer(recorder)
        .add_classifier(_RecordingClassifier(schema))
    )
    instance = elec.next_instance()
    pipeline.predict(instance)
    pipeline.train(instance)
    assert len(recorder.transformed) == 2
    assert len(recorder.trained) == 1


class _TrainsItsOwnWay(ClassifierPipelineElement):
    """A classifier element that overrides only how it trains."""

    def __init__(self, learner):
        super().__init__(learner)
        self.trained = 0

    def pass_forward(self, instance):
        self.trained += 1
        return super().pass_forward(instance)


def test_a_training_override_on_a_learner_keeps_predictions_live(elec):
    schema = elec.get_schema()
    element = _TrainsItsOwnWay(_RecordingClassifier(schema))
    pipeline = ClassifierPipeline([element])
    waiting = elec.next_instance()
    assert pipeline.predict(waiting) == 0
    pipeline.train(LabeledInstance.from_array(schema, elec.next_instance().x, 1))
    assert pipeline.predict(waiting) == 1
    np.testing.assert_array_equal(pipeline.predict_proba(waiting), [0, 1])
    pipeline.train(waiting)
    # The override ran for both instances, with and without a prediction.
    assert element.trained == 2


class _CountsItsTraining(BasePipeline):
    """A nested pipeline that overrides only how it trains."""

    trained = 0

    def pass_forward(self, instance):
        self.trained += 1
        return super().pass_forward(instance)


def test_a_nested_pipeline_with_a_training_override_trains_its_own_way(elec):
    schema = elec.get_schema()
    classifier = _RecordingClassifier(schema)
    inner = _CountsItsTraining().add_pipeline_element(
        ClassifierPipelineElement(classifier)
    )
    pipeline = ClassifierPipeline([inner])
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 0
    pipeline.train(instance)
    assert inner.trained == 1
    assert classifier.trained == [tuple(instance.x)]


@pytest.mark.parametrize("waiting", [False, True])
def test_a_step_added_while_waiting_gets_the_current_prediction(elec, waiting):
    schema = elec.get_schema()
    inner = BasePipeline()
    pipeline = (
        ClassifierPipeline()
        .add_classifier(_RecordingClassifier(schema))
        .add_pipeline_element(inner)
        .add_classifier(_AboveFifty(schema))
    )
    instance = elec.next_instance()
    if waiting:
        pipeline.predict(instance)
    # The first learner now predicts 1.
    pipeline.train(LabeledInstance.from_array(schema, elec.next_instance().x, 1))
    step = _ShiftWhenPredictedOne(schema)
    inner.add_pipeline_element(step)
    assert pipeline.predict(instance) == 1
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [0, 1])
    assert step.predictions == [1]


def _shifted(instance, amount=100):
    x = instance.x.copy()
    x[0] += amount
    return LabeledInstance.from_array(instance.schema, x, instance.y_index)


class _ShiftingClassifierPipeline(ClassifierPipeline):
    """Adds 100 to the first feature before predicting and training."""

    def pass_forward_predict(self, instance, prediction=None):
        return super().pass_forward_predict(_shifted(instance), prediction)

    def pass_forward(self, instance):
        return super().pass_forward(_shifted(instance))


class _ShiftWhenTraining(ClassifierPipeline):
    """Adds 100 to the first feature before training only."""

    def pass_forward(self, instance):
        return super().pass_forward(_shifted(instance))


class _AboveFiftyRecordingTraining(_AboveFifty):
    def __init__(self, schema):
        super().__init__(schema)
        self.trained = []

    def train(self, instance):
        self.trained.append(float(instance.x[0]))


@pytest.mark.parametrize("nested", [False, True])
def test_a_pipeline_that_overrides_both_methods_keeps_them(elec, nested):
    schema = elec.get_schema()
    learner = _AboveFiftyRecordingTraining(schema)
    pipeline = _ShiftingClassifierPipeline().add_classifier(learner)
    if nested:
        pipeline = ClassifierPipeline([pipeline])
    instance = LabeledInstance.from_array(
        schema, np.full(schema.get_num_attributes(), 1.0), 0
    )
    assert pipeline.predict(instance) == 1
    pipeline.train(instance)
    pipeline.train(_shifted(instance, 1))
    assert learner.trained == [101, 102]


class _WithoutElements(BasePipeline):
    """Overrides both methods and does not call ``super().__init__()``."""

    def __init__(self, learner):
        self.learner = learner

    def pass_forward_predict(self, instance, prediction=None):
        return instance, self.learner.predict(instance)

    def pass_forward(self, instance):
        self.learner.train(instance)
        return instance


def test_a_nested_pipeline_without_elements_keeps_working(elec):
    learner = _RecordingClassifier(elec.get_schema())
    pipeline = ClassifierPipeline([_WithoutElements(learner)], validate_schema=False)
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 0
    pipeline.train(instance)
    assert learner.trained == [tuple(instance.x)]


@pytest.mark.parametrize("nested", [False, True])
def test_a_pipeline_that_overrides_only_training_keeps_it(elec, nested):
    schema = elec.get_schema()
    learner = _AboveFiftyRecordingTraining(schema)
    pipeline = _ShiftWhenTraining().add_classifier(learner)
    if nested:
        pipeline = ClassifierPipeline([pipeline])
    instance = LabeledInstance.from_array(
        schema, np.full(schema.get_num_attributes(), 1.0), 0
    )
    assert pipeline.predict(instance) == 0
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [1, 0])
    pipeline.train(instance)
    assert learner.trained == [101]


def test_a_regressor_pipeline_that_overrides_both_methods_keeps_them():
    schema = Schema.from_custom(["x", "y"], "y")

    def sample(value):
        return RegressionInstance.from_array(schema, np.array([float(value)]), 0.0)

    class Identity(Regressor):
        def __init__(self):
            super().__init__(schema=schema)
            self.trained = []

        def predict(self, instance):
            return float(instance.x[0])

        def train(self, instance):
            self.trained.append(float(instance.x[0]))

    class Shifting(RegressorPipeline):
        def pass_forward_predict(self, instance, prediction=None):
            return super().pass_forward_predict(sample(instance.x[0] + 100), prediction)

        def pass_forward(self, instance):
            return super().pass_forward(sample(instance.x[0] + 100))

    learner = Identity()
    pipeline = Shifting().add_regressor(learner)
    first = sample(1)
    assert pipeline.predict(first) == 101
    pipeline.train(first)
    pipeline.train(sample(2))
    assert learner.trained == [101, 102]


class _Alternating(_FixedClassifier):
    """Predicts 1, 0, 1, ... and counts how often it is asked."""

    def __init__(self, schema):
        super().__init__(schema, 0)
        self.calls = 0

    def predict(self, instance):
        self.calls += 1
        return self.calls % 2


def test_detectors_added_while_waiting_see_the_returned_prediction(elec):
    schema = elec.get_schema()
    learner, inner, seen = _Alternating(schema), BasePipeline(), []
    pipeline = ClassifierPipeline().add_classifier(learner).add_pipeline_element(inner)
    instance = elec.next_instance()
    assert pipeline.predict(instance) == 1
    for _ in range(2):
        inner.add_drift_detector(ADWIN(), lambda x, pred: seen.append(pred) or 0.0)
    second = pipeline.predict(instance)
    # The learner is asked once more, not once for each added detector.
    assert (learner.calls, seen) == (2, [second, second])


class _AlternatingVotes(_FixedClassifier):
    """Keeps the default predict; its votes alternate and are counted."""

    def __init__(self, schema):
        super().__init__(schema, 0)
        self.calls = 0

    predict = Classifier.predict

    def predict_proba(self, instance):
        self.calls += 1
        return np.eye(self.schema.get_num_classes())[self.calls % 2]


def test_predict_proba_reuses_the_votes_it_predicted_with(elec):
    schema = elec.get_schema()
    learner, seen = _AlternatingVotes(schema), []
    pipeline = (
        ClassifierPipeline()
        .add_classifier(learner)
        .add_drift_detector(ADWIN(), lambda x, pred: seen.append(pred) or 0.0)
    )
    instance = elec.next_instance()
    result = pipeline.predict_proba(instance)
    assert learner.calls == 1
    assert seen == [int(np.argmax(result))]
    # A later call asks again, so it follows the learner.
    np.testing.assert_array_equal(pipeline.predict_proba(instance), [1, 0])
    assert learner.calls == 2


def test_predict_proba_asks_again_if_predict_is_overridden(elec):
    schema = elec.get_schema()

    class Counting(_FixedClassifier):
        calls = 0

        def predict_proba(self, instance):
            self.calls += 1
            return super().predict_proba(instance)

    learner = Counting(schema, 1)
    pipeline = ClassifierPipeline().add_classifier(learner)
    np.testing.assert_array_equal(pipeline.predict_proba(elec.next_instance()), [0, 1])
    # predict is its own, so its probabilities are asked for separately.
    assert learner.calls == 1


class _DefaultPredict(_FixedClassifier):
    """Keeps the default predict, so its probabilities can be reused."""

    predict = Classifier.predict


class _SofterProbabilities(ClassifierPipelineElement):
    """A classifier element that overrides only the probabilities."""

    def predict_proba(self, instance):
        return 0.5 * super().predict_proba(instance) + 0.25


def test_predict_proba_uses_an_override_on_the_classifier_element(elec):
    pipeline = ClassifierPipeline(
        [_SofterProbabilities(_DefaultPredict(elec.get_schema(), 0))]
    )
    instance = elec.next_instance()
    # The first call for an instance and a later one give the same.
    for _ in range(2):
        np.testing.assert_array_equal(pipeline.predict_proba(instance), [0.75, 0.25])
    assert pipeline.predict(instance) == 0


def test_predict_uses_a_method_set_on_one_learner_or_on_a_stub(elec):
    schema = elec.get_schema()
    changed = _DefaultPredict(schema, 0)
    changed.predict = lambda instance: 1
    stub = Mock(spec=Classifier, schema=schema)
    stub.predict.return_value = 1
    for learner in (changed, stub):
        pipeline = ClassifierPipeline().add_classifier(learner)
        assert pipeline.predict(elec.next_instance()) == 1


def test_max_pending_must_not_be_negative():
    with pytest.raises(ValueError, match="max_pending"):
        ClassifierPipeline(max_pending=-1)


# ============================================================================
# Exhaustive transformer coverage
#
# CapyMOA has few transformers, so the inventory below is the complete list of
# `moa.streams.filters` reachable through `MOATransformer`, surveyed against
# ElectricityTiny, CovtypeTiny and FriedTiny on 2026-09-17.
# ============================================================================

#: Filters that rewrite values but keep the attribute set.
FEATURE_PRESERVING_FILTERS = [
    AddNoiseFilter,
    NormalisationFilter,
    StandardisationFilter,
    ReplacingMissingValuesFilter,
]

#: Filters that change the attribute set. The hashing trick is the only one
#: reachable today -- SelectAttributesFilter would be the natural second, but it
#: is not a `moa.streams.filters.StreamFilter` and FilteredQueueStream rejects it.
FEATURE_CHANGING_FILTERS = [(HashingTrickFilter, "-d 3", 3)]

#: Filters that raise inside MOA before producing anything. Verified identical on
#: `upstream/main`, so this is pre-existing breakage rather than a regression.
BROKEN_FILTERS = [
    (RemoveDiscreteAttributeFilter, None),
    (RBFFilter, "-h 3"),
    (ReLUFilter, "-h 50"),
    (RandomProjectionFilter, "-d 3"),
]

STREAMS = [ElectricityTiny, CovtypeTiny, FriedTiny]


def _ids(items):
    return [getattr(i, "__name__", str(i)) for i in items]


@pytest.mark.parametrize("stream_cls", STREAMS, ids=_ids(STREAMS))
@pytest.mark.parametrize(
    "filter_cls", FEATURE_PRESERVING_FILTERS, ids=_ids(FEATURE_PRESERVING_FILTERS)
)
def test_transformer_reports_the_shape_it_actually_emits(filter_cls, stream_cls):
    """The invariant this change exists to enforce, over every usable filter.

    Whatever a transformer reports as its output schema must match the number of
    features the instances it emits actually carry. A mismatch here is the silent
    corruption described in backlog#154.
    """
    stream = stream_cls()
    transformer = MOATransformer(schema=stream.get_schema(), moa_filter=filter_cls())
    transformed = transformer.transform_instance(stream.next_instance())

    assert transformer.get_schema().get_num_attributes() == len(transformed.x)


@pytest.mark.parametrize("stream_cls", STREAMS, ids=_ids(STREAMS))
@pytest.mark.parametrize(
    "filter_cls", FEATURE_PRESERVING_FILTERS, ids=_ids(FEATURE_PRESERVING_FILTERS)
)
def test_feature_preserving_filters_stay_compatible(filter_cls, stream_cls):
    """These rewrite values only, so a learner built on the input still fits."""
    stream = stream_cls()
    in_schema = stream.get_schema()
    transformer = MOATransformer(schema=in_schema, moa_filter=filter_cls())
    transformer.transform_instance(stream.next_instance())

    assert transformer.get_schema().is_compatible_with(in_schema)
    assert transformer.get_schema().describe_difference(in_schema) == []


@pytest.mark.parametrize("stream_cls", STREAMS, ids=_ids(STREAMS))
@pytest.mark.parametrize("filter_cls,cli,expected", FEATURE_CHANGING_FILTERS)
def test_feature_changing_filter_reports_its_new_shape(
    filter_cls, cli, expected, stream_cls
):
    """A filter that resizes the feature set must report the new size, not the old."""
    stream = stream_cls()
    in_schema = stream.get_schema()
    transformer = MOATransformer(schema=in_schema, moa_filter=filter_cls(), CLI=cli)
    transformed = transformer.transform_instance(stream.next_instance())

    assert len(transformed.x) == expected
    assert transformer.get_schema().get_num_attributes() == expected
    assert transformer.get_input_schema() is in_schema
    assert not transformer.get_schema().is_compatible_with(in_schema)


@pytest.mark.parametrize("stream_cls", STREAMS, ids=_ids(STREAMS))
@pytest.mark.parametrize(
    "filter_cls", FEATURE_PRESERVING_FILTERS, ids=_ids(FEATURE_PRESERVING_FILTERS)
)
def test_feature_preserving_filter_knows_its_output_before_data(filter_cls, stream_cls):
    """MOA publishes no header before data, so this rests on preserves_attributes.

    Also keeps MOATransformer's list of value-only filters in step with
    FEATURE_PRESERVING_FILTERS above.
    """
    transformer = MOATransformer(
        schema=stream_cls().get_schema(), moa_filter=filter_cls()
    )
    assert transformer.preserves_attributes
    assert transformer.is_output_schema_known()


@pytest.mark.parametrize("filter_cls,cli,expected", FEATURE_CHANGING_FILTERS)
def test_feature_changing_filter_output_is_unknown_until_data(
    filter_cls, cli, expected, elec
):
    transformer = MOATransformer(
        schema=elec.get_schema(), moa_filter=filter_cls(), CLI=cli
    )
    assert not transformer.preserves_attributes
    assert not transformer.is_output_schema_known()

    transformer.transform_instance(elec.next_instance())
    assert transformer.is_output_schema_known()


@pytest.mark.parametrize(
    "filter_cls,cli", BROKEN_FILTERS, ids=_ids([f for f, _ in BROKEN_FILTERS])
)
def test_filters_moa_cannot_run_in_a_pipeline(filter_cls, cli, elec):
    """Document the filters that fail inside MOA, so the inventory stays honest.

    These raise identically on `upstream/main`, with or without explicit options.
    If one starts working -- after a `moa.jar` refresh, say -- this test fails:
    move it into FEATURE_PRESERVING_FILTERS or FEATURE_CHANGING_FILTERS above so
    the exhaustive tests start covering it.

    Note where the failure lands. `RemoveDiscreteAttributeFilter` constructs and
    "transforms" without complaint; the instance it returns simply carries no
    header, so it raises when `x` is read. `Instance.x` is lazy, so a test that
    stops at transform_instance() sees nothing wrong.
    """
    with pytest.raises(JException):
        transformer = MOATransformer(
            schema=elec.get_schema(), moa_filter=filter_cls(), CLI=cli
        )
        transformed = transformer.transform_instance(elec.next_instance())
        _ = transformed.x


# ============================================================================
# Mismatched schemas must be refused, with an error that says why
# ============================================================================

MISMATCHED_PAIRS = [
    (ElectricityTiny, CovtypeTiny),
    (ElectricityTiny, FriedTiny),
    (CovtypeTiny, ElectricityTiny),
    (CovtypeTiny, FriedTiny),
    (FriedTiny, ElectricityTiny),
    (FriedTiny, CovtypeTiny),
]


@pytest.mark.parametrize(
    "pipeline_stream,learner_stream",
    MISMATCHED_PAIRS,
    ids=[f"{a.__name__}->{b.__name__}" for a, b in MISMATCHED_PAIRS],
)
def test_rejects_an_element_built_on_a_different_stream(
    pipeline_stream, learner_stream
):
    """Joining two streams that do not match must fail loudly at wiring time."""
    pipeline = BasePipeline(schema=pipeline_stream().get_schema())
    foreign = MOATransformer(
        schema=learner_stream().get_schema(), moa_filter=NormalisationFilter()
    )
    with pytest.raises(ValueError, match="different schema"):
        pipeline.add_transformer(foreign)


def test_error_names_the_attribute_count_mismatch(elec):
    pipeline = BasePipeline(schema=elec.get_schema())
    foreign = MOATransformer(
        schema=CovtypeTiny().get_schema(), moa_filter=NormalisationFilter()
    )
    with pytest.raises(ValueError) as excinfo:
        pipeline.add_transformer(foreign)

    message = str(excinfo.value)
    assert "number of attributes" in message
    assert "54" in message and "6" in message
    assert "class labels" in message


def test_error_names_the_task_mismatch(elec):
    """Classification and regression schemas must never be silently interchanged."""
    pipeline = BasePipeline(schema=elec.get_schema())
    regression = MOATransformer(
        schema=FriedTiny().get_schema(), moa_filter=NormalisationFilter()
    )
    with pytest.raises(ValueError, match="task: regression != classification"):
        pipeline.add_transformer(regression)


def test_rejects_a_learner_that_ignores_a_feature_reducing_transformer(elec):
    """The motivating case: the transformer emits 3 features, the learner expects 6."""
    pipeline = ClassifierPipeline().add_transformer(_hasher(elec.get_schema(), 3))
    pipeline.pass_forward(elec.next_instance())

    with pytest.raises(ValueError, match="different schema"):
        pipeline.add_classifier(
            OnlineBagging(schema=elec.get_schema(), ensemble_size=3)
        )


def test_reducing_transformer_is_not_detectable_before_the_first_instance(elec):
    """A known limit, asserted so it is a decision rather than a surprise.

    MOA publishes a filter's output header only once an instance has passed
    through, so a pipeline assembled and never run cannot know the feature set
    shrank, and the mismatched learner is accepted.
    """
    pipeline = ClassifierPipeline().add_transformer(_hasher(elec.get_schema(), 3))
    pipeline.add_classifier(OnlineBagging(schema=elec.get_schema(), ensemble_size=3))
    assert len(pipeline.elements) == 2


def test_rejects_chaining_transformers_from_different_streams(elec):
    first = _normaliser(elec.get_schema())
    second = MOATransformer(
        schema=FriedTiny().get_schema(), moa_filter=AddNoiseFilter()
    )
    pipeline = BasePipeline().add_transformer(first)

    with pytest.raises(ValueError, match="different schema"):
        pipeline.add_transformer(second)


def test_rejects_a_mismatched_nested_pipeline(elec):
    inner = BasePipeline().add_transformer(_normaliser(elec.get_schema()))
    outer = BasePipeline().add_transformer(
        MOATransformer(
            schema=FriedTiny().get_schema(), moa_filter=NormalisationFilter()
        )
    )
    with pytest.raises(ValueError, match="different schema"):
        outer.add_pipeline_element(inner)


@pytest.mark.parametrize(
    "pipeline_stream,learner_stream",
    MISMATCHED_PAIRS,
    ids=[f"{a.__name__}->{b.__name__}" for a, b in MISMATCHED_PAIRS],
)
def test_validation_disabled_accepts_every_mismatch(pipeline_stream, learner_stream):
    """The escape hatch must work for all of them, not just the easy ones."""
    pipeline = BasePipeline(
        schema=pipeline_stream().get_schema(), validate_schema=False
    )
    pipeline.add_transformer(
        MOATransformer(
            schema=learner_stream().get_schema(), moa_filter=NormalisationFilter()
        )
    )
    assert len(pipeline.elements) == 1


@pytest.mark.parametrize("stream_cls", STREAMS, ids=_ids(STREAMS))
def test_matching_wiring_is_never_rejected(stream_cls):
    """No false positives: a correctly wired pipeline must build without complaint."""
    stream = stream_cls()
    transformer = MOATransformer(
        schema=stream.get_schema(), moa_filter=NormalisationFilter()
    )
    pipeline = BasePipeline().add_transformer(transformer)
    pipeline.add_transformer(
        MOATransformer(schema=transformer.get_schema(), moa_filter=AddNoiseFilter())
    )
    assert len(pipeline.elements) == 2


# ============================================================================
# Jupyter rendering (_repr_html_), backlog#154 workstream 3
# ============================================================================


def _full_pipeline(stream):
    """Transformers, a classifier and a drift detector: one step of each kind."""
    from capymoa.drift.monitors import prediction_is_correct

    normaliser = _normaliser(stream.get_schema())
    return (
        ClassifierPipeline()
        .add_transformer(normaliser)
        .add_classifier(OnlineBagging(schema=normaliser.get_schema(), ensemble_size=5))
        .add_drift_detector(ADWIN(), prediction_is_correct())
    )


class _TagBalance(HTMLParser):
    """Record tags that are opened but not closed in the right order."""

    def __init__(self):
        super().__init__()
        self.stack, self.errors = [], []

    def handle_starttag(self, tag, attrs):
        self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}>, open: {self.stack}")
        else:
            self.stack.pop()


def test_repr_html_names_every_step(elec):
    html = _full_pipeline(elec)._repr_html_()
    for name in ("NormalisationFilter", "OnlineBagging", "ADWINChangeDetector"):
        assert name in html


def test_repr_html_labels_each_kind_of_step(elec):
    html = _full_pipeline(elec)._repr_html_()
    for kind in ("Transformer", "Classifier", "Drift detector"):
        assert kind in html


def test_repr_html_shows_the_parameters_of_a_step(elec):
    """The sklearn-style detail: a step expands to show its get_params()."""
    html = _full_pipeline(elec)._repr_html_()
    assert "<details" in html
    assert "ensemble_size" in html
    assert "delta" in html, "the drift detector's parameters should show too"


def test_repr_html_names_what_a_drift_detector_monitors(elec):
    html = _full_pipeline(elec)._repr_html_()
    assert "monitors prediction_is_correct" in html


def test_repr_html_shows_a_shrinking_feature_set(elec):
    pipeline = ClassifierPipeline().add_transformer(_hasher(elec.get_schema(), 3))
    pipeline.pass_forward(elec.next_instance())
    assert "6 &rarr; 3 attributes" in pipeline._repr_html_()


_UNKNOWN_NOTE = "unknown until an instance has passed through"


def test_repr_html_marks_an_output_not_known_yet(elec):
    """Before data, a filter that may resize the features shows `?`, not a guess."""
    pipeline = ClassifierPipeline().add_transformer(_hasher(elec.get_schema(), 3))
    html = pipeline._repr_html_()
    assert "6 &rarr; ? attributes" in html
    assert _UNKNOWN_NOTE in html
    assert "6 attributes" not in html, "the old guess, the input size, must not show"


def test_repr_html_drops_the_mark_once_data_has_flowed(elec):
    pipeline = ClassifierPipeline().add_transformer(_hasher(elec.get_schema(), 3))
    pipeline.pass_forward(elec.next_instance())
    html = pipeline._repr_html_()
    assert "?" not in re.sub(r"<style>.*?</style>", "", html, flags=re.DOTALL)
    assert _UNKNOWN_NOTE not in html


def test_repr_html_does_not_mark_a_filter_that_keeps_the_attributes(elec):
    html = ClassifierPipeline().add_transformer(_normaliser(elec.get_schema()))
    html = html._repr_html_()
    assert "6 attributes" in html
    assert _UNKNOWN_NOTE not in html


def test_repr_html_marks_a_nested_pipeline_whose_output_is_unknown(elec):
    inner = BasePipeline().add_transformer(_hasher(elec.get_schema(), 3))
    html = ClassifierPipeline([inner])._repr_html_()
    assert html.count("&rarr; ? attributes") == 3, "inner step, inner and outer heads"
    assert html.count(_UNKNOWN_NOTE) == 1, "one note per diagram"


def test_repr_html_nests_inner_pipelines(elec):
    inner = BasePipeline().add_transformer(_normaliser(elec.get_schema()))
    outer = ClassifierPipeline([inner])
    html = outer._repr_html_()
    assert html.count('class="cm-nested"') == 1
    assert "BasePipeline" in html and "ClassifierPipeline" in html


def test_repr_html_handles_an_empty_pipeline():
    assert "no steps" in BasePipeline()._repr_html_()


@pytest.mark.parametrize(
    "pipeline_cls", [BasePipeline, ClassifierPipeline, RegressorPipeline]
)
def test_repr_html_works_for_every_pipeline_type(pipeline_cls):
    assert pipeline_cls()._repr_html_().startswith("<div")


class _HostileStep:
    """A custom pipeline element whose name and parameters are markup.

    Deliberately not a subclass of a known element type: those are named from
    other attributes (a transformer from its MOA filter), so only a custom
    element reaches the code path that names a step by ``str()``.
    """

    def pass_forward(self, instance):
        return instance

    def pass_forward_predict(self, instance, prediction=None):
        return instance, prediction

    def get_schema(self):
        return None

    def get_input_schema(self):
        return None

    def __str__(self):
        return "<script>alert(1)</script>"


def test_repr_html_escapes_step_names():
    """A step's name is text, never markup."""
    html = BasePipeline().add_pipeline_element(_HostileStep())._repr_html_()
    assert "<script>" not in html
    assert (
        '<span class="cm-name">&lt;script&gt;alert(1)&lt;/script&gt;</span>' in html
    ), "the name itself must be escaped, not only the text fallback"


def test_repr_html_is_well_formed(elec):
    for pipeline in (_full_pipeline(elec), BasePipeline()):
        checker = _TagBalance()
        checker.feed(pipeline._repr_html_())
        assert checker.errors == []
        assert checker.stack == [], f"unclosed tags: {checker.stack}"


def test_repr_html_scopes_styles_to_each_render(elec):
    """Two pipelines in one notebook must not share, or fight over, styles."""
    first = _full_pipeline(elec)._repr_html_()
    second = BasePipeline()._repr_html_()
    first_id = re.search(r'id="(capymoa-pipeline-\d+)"', first).group(1)
    second_id = re.search(r'id="(capymoa-pipeline-\d+)"', second).group(1)
    assert first_id != second_id
    assert "#ROOT" not in first, "the style placeholder must be replaced"
    assert f"#{first_id} .cm-step" in first


def test_repr_html_falls_back_to_text_without_styles(elec):
    """Viewers that strip <style> must still show something readable."""
    pipeline = _full_pipeline(elec)
    html = pipeline._repr_html_()
    assert '<pre class="cm-fallback">' in html
    assert str(pipeline).split(" | ")[0] in html
    assert 'class="cm-container" hidden' in html


def test_repr_html_does_not_theme_by_operating_system():
    """Regression: a dark palette keyed on the OS drew dark boxes on light notebooks.

    `prefers-color-scheme` reports the operating system, not the notebook, so
    the diagram inherits the notebook's colours instead.
    """
    css = re.search(r"<style>(.*?)</style>", BasePipeline()._repr_html_(), re.DOTALL)
    assert "prefers-color-scheme" not in css.group(1)
    assert "color: inherit" in css.group(1)


def test_repr_html_returns_none_rather_than_raising(monkeypatch):
    """A broken display hook must let Jupyter fall back to text, not show a traceback."""
    import capymoa.stream.preprocessing._html as html_module

    def broken(pipeline):
        raise RuntimeError("renderer bug")

    monkeypatch.setattr(html_module, "render", broken)
    assert BasePipeline()._repr_html_() is None
