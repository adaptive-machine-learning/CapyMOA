# ---
# jupyter:
#   jupytext:
#     default_lexer: ipython3
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Pipelines and transformers
#
# This notebook showcases the current version of data processing pipelines in CapyMOA.
#
# * Includes examples of how preprocessing can be accomplished via pipelines and transformers.
# * Transformers transform an instance, e.g., using standardisation, normalisation, etc.
# * Pipelines bundle transformers, drift detectors, and learners (classifiers, regressors, clustering algorithms etc.)
# * Some pipelines act as classifiers or regressors.
#
# ---
#
# <span style="color:red"><b>Please note that this feature is still under development; some functionality might not yet be available or change in future releases.</b></span>
#
# *More information about CapyMOA can be found at* https://www.capymoa.org.
#
# **last update on 28/11/2025**

# %% [markdown]
# ## Introduction
#
# We've redesigned the pipeline API to be more flexible and modular compared to the initial version.
#
# - The new API is now generic, meaning it can handle all types of data stream algorithms (e.g., classifiers, regressors, data transformations, change detectors, clustering etc). The only requirement is that there exists a `PipelineElement` class compatible with the algorithm. This class represents a single step within the pipeline and provides a unified interface for the overall pipeline object (which is of type `BasePipeline`).
# - A pipeline can also function as a `PipelineElement`. This allows for the creation of smaller pipelines that can be combined into a larger pipeline. For instance, you could create separate data cleaning, transformation, and prediction pipelines and then integrate them into one comprehensive pipeline.
# - Besides the vanilla `BasePipeline`, we currently support `ClassifierPipeline` and `RegressorPipeline`. These classes act as CapyMOA `Classifiers` and `Regressors`, meaning they support `predict` and `train`.
# - Adding drift detectors to a pipeline and specifying their behavior and position within the pipeline is flexible and intuitive.
#
# This notebook explores these various options with examples.

# %% [markdown]
# ### PipelineElements and their structure
#
# We currently support four types of pipeline elements: `ClassifierPipelineElement`, `RegressorPipelineElement`, `TransformerPipelineElement`, and `DriftDetectorPipelineElement`. They all implement the `PipelineElement` protocol, which provides two functions:
#
# 1. `pass_forward(instance) -> Instance`
#     - Passes the instance through the pipeline.
#     - The specific action taken depends on the type of pipeline element.
#     - For example, a `TransformerPipelineElement` applies a transformation to the instance.
# 2. `pass_forward_predict(instance, prediction) -> Tuple[Instance, Any]`
#     - Similar to `pass_forward` but can also pass along a prediction.
#     - For example, a classifier could predict the instance's label and then pass the tuple `(instance, prediction)` to the next element in the pipeline.
#
# This protocol offers great flexibility. For instance, one could develop a `ClusteringPipelineElement` that performs clustering and then passes the instance and clustering result to the next element in the pipeline.
#
# Let's now look at the currently supported pipeline elements.

# %% [markdown]
# #### TransformerPipelineElement
#
# This element is initialized with a CapyMOA `Transformer`.
# - `pass_forward` transforms and returns the provided instance.
# - `pass_forward_predict` transforms the provided instance and returns the transformed instance and the input prediction.

# %% [markdown]
# #### ClassifierPipelineElement and RegressorPipelineElement
#
# These elements are initialised with a CapyMOA `Classifier` or `Regressor`.
# - `pass_forward` trains the learner on the provided instance.
# - `pass_forward_predict` predicts the label/value of the instance and returns `(instance, prediction)`.

# %% [markdown]
# #### DriftDetectorPipelineElement
#
# This element is initialised with a CapyMOA `BaseDriftDetector` and a callable `prepare_drift_detector_input_func` that takes an instance as input and returns the input for the change detector.
# - `pass_forward` does nothing.
# - `pass_forward_predict` updates the change detector. Internally, the drift detector calls `prepare_drift_detector_input_func` and passes the output to the change detector.
#
# The `prepare_drift_detector_input_func` offers flexibility: it can be used to select a subset of features for the drift detector to monitor (e.g., for unsupervised drift detection), to compute the prediction error (e.g., for regression), or to check if the prediction matches the label (for classification).

# %% [markdown]
# #### BasePipeline (and inheritors)
# Pipelines themselves are pipeline elements, allowing you to combine them into larger pipelines.
# - `pass_forward` calls `pass_forward` on all its elements.
# - `pass_forward_predict` calls `pass_forward_predict` on all its elements.

# %% [markdown]
# ## Running online bagging without any preprocessing
#
# First, let us have a look at a simple test-then-train classification example without pipelines.
# - We loop over the instances of the data stream.
# - Make a prediction.
# - Update the evaluator with the prediction and label.
# - And then train the classifier on the instance.

# %% tags=["remove-cell"]
# This cell is hidden on capymoa.org. See docs/contributing/docs.rst
from capymoa._nbmock import is_nb_fast, mock_datasets

if is_nb_fast():
    mock_datasets()

# %%
## Test-then-train loop
from capymoa.classifier import OnlineBagging
from capymoa.datasets import Electricity
from capymoa.classifier.evaluate import ClassificationEvaluator

## Opening a file as a stream
elec_stream = Electricity()

# Creating a learner
ob_learner = OnlineBagging(schema=elec_stream.get_schema(), ensemble_size=5)

# Creating the evaluator
ob_evaluator = ClassificationEvaluator(schema=elec_stream.get_schema())

while elec_stream.has_more_instances():
    instance = elec_stream.next_instance()

    prediction = ob_learner.predict(instance)
    ob_evaluator.update(instance.y_index, prediction)
    ob_learner.train(instance)

ob_evaluator.accuracy()

# %% [markdown]
# ## Schemas in pipelines
#
# A pipeline knows the shape of the data flowing through it, and checks that its elements agree.
#
# Two schemas matter, and they are not always the same one:
#
# * `get_input_schema()` -- what the pipeline **consumes**. This is also `pipeline.schema`, because that is what a `Classifier` or `Regressor` means by `schema`: the instances handed to `train` and `predict`.
# * `get_schema()` -- what the pipeline **emits** to whatever comes next. A transformer may add, drop or rewrite attributes, in which case this differs from the input.

# %% [markdown]
# ### What a pipeline consumes and what it emits
#
# Normalisation rewrites values but keeps the attribute set, so here the two agree.

# %%
from moa.streams.filters import NormalisationFilter

from capymoa.classifier import OnlineBagging
from capymoa.datasets import ElectricityTiny
from capymoa.stream.preprocessing import ClassifierPipeline, MOATransformer

stream = ElectricityTiny()

normaliser = MOATransformer(
    schema=stream.get_schema(), moa_filter=NormalisationFilter()
)
pipeline = (
    ClassifierPipeline()
    .add_transformer(normaliser)
    .add_classifier(OnlineBagging(schema=normaliser.get_schema(), ensemble_size=5))
)

print("consumes:", pipeline.get_input_schema().get_num_attributes(), "attributes")
print("emits   :", pipeline.get_schema().get_num_attributes(), "attributes")
print("pipeline.schema is the input schema:", pipeline.schema is stream.get_schema())

# %% [markdown]
# ### Transformers that change the feature set
#
# Some filters do change it. The hashing trick projects the features onto a space of the size you ask for, and the pipeline reports the new shape rather than the old one.

# %%
from moa.streams.filters import HashingTrickFilter

stream = ElectricityTiny()

# The hashing trick projects the features onto a smaller space.
hasher = MOATransformer(
    schema=stream.get_schema(), moa_filter=HashingTrickFilter(), CLI="-d 3"
)
transformed = hasher.transform_instance(stream.next_instance())

print("in :", hasher.get_input_schema().get_num_attributes(), "attributes")
print("out:", hasher.get_schema().get_num_attributes(), "attributes")
print("the instance really does carry", len(transformed.x), "features")

# %% [markdown]
# ### Mismatched schemas are refused
#
# Wiring together two streams that do not match is a mistake worth catching at build time. The error names what differs.

# %%
from capymoa.datasets import FriedTiny

stream = ElectricityTiny()
pipeline = ClassifierPipeline().add_transformer(
    MOATransformer(schema=stream.get_schema(), moa_filter=NormalisationFilter())
)

# FriedTiny is a regression stream with 10 attributes; Electricity is a
# classification stream with 6. Joining them is a mistake, and saying so early
# is more useful than a confusing failure thousands of instances later.
try:
    pipeline.add_transformer(
        MOATransformer(
            schema=FriedTiny().get_schema(), moa_filter=NormalisationFilter()
        )
    )
except ValueError as error:
    print(error)

# %% [markdown]
# The same check applies to a learner placed after a transformer that resized the features:

# %%
stream = ElectricityTiny()
pipeline = ClassifierPipeline().add_transformer(hasher)

# The pipeline now emits 3 features, so a learner built on the original 6 does
# not fit. The check only fires once an instance has flowed, because MOA
# publishes a filter's output header only after it has seen one.
pipeline.pass_forward(stream.next_instance())

try:
    pipeline.add_classifier(OnlineBagging(schema=stream.get_schema(), ensemble_size=5))
except ValueError as error:
    print(error)

# %% [markdown]
# ### Turning the check off
#
# Pass `validate_schema=False` when you know better than the check -- for a custom `PipelineElement` whose schema CapyMOA cannot infer, say.

# %%
relaxed = ClassifierPipeline(validate_schema=False)
relaxed.add_transformer(
    MOATransformer(
        schema=ElectricityTiny().get_schema(), moa_filter=NormalisationFilter()
    )
)
relaxed.add_transformer(
    MOATransformer(schema=FriedTiny().get_schema(), moa_filter=NormalisationFilter())
)
print("accepted", len(relaxed.elements), "elements with validation off")

# %% [markdown]
# ## Transforming instances using pipelines
#
# If we want to perform some preprocessing, such as normalisation or feature transformation, or a combination of both, we can chain multiple `Transformer`s within a pipeline. The most basic pipeline class `BasePipeline` already supports this.
#
# Creating a basic pipeline consists of the following steps:
# 1. Create a stream instance.
# 2. Initialise the transformers.
# 3. Create the `BasePipeline`.
# 4. Add the transformers to the pipeline.
# 5. Call `pass_forward` to apply the transformations.

# %%
from moa.streams.filters import AddNoiseFilter, NormalisationFilter

from capymoa.stream.preprocessing import BasePipeline, MOATransformer

elec_stream = Electricity()

# Creating the transformers
normalisation_transformer = MOATransformer(
    schema=elec_stream.get_schema(), moa_filter=NormalisationFilter()
)
add_noise_transformer = MOATransformer(
    schema=normalisation_transformer.get_schema(), moa_filter=AddNoiseFilter()
)

# Creating and populating the pipeline
pipeline = BasePipeline()

# Add the transformers to the pipeline. We can change the calls to add_transformer, as they return self
pipeline = pipeline.add_transformer(normalisation_transformer).add_transformer(
    add_noise_transformer
)

# Creating a learner
ob_learner = OnlineBagging(schema=add_noise_transformer.get_schema(), ensemble_size=5)

# Creating the evaluator
ob_evaluator = ClassificationEvaluator(schema=elec_stream.get_schema())

while elec_stream.has_more_instances():
    instance = elec_stream.next_instance()
    transformed_instance = pipeline.pass_forward(instance)
    prediction = ob_learner.predict(transformed_instance)
    ob_evaluator.update(instance.y_index, prediction)
    ob_learner.train(transformed_instance)

ob_evaluator.accuracy()

# %% [markdown]
# ## Online Bagging using pipelines and transformers
#
# Similar as classifiers, a `ClassifierPipeline` supports `train` and `test`. Hence, we can use it in the same way as we would use other capymoa classifiers.
#
# - When calling `predict`, the pipeline object internally calls `pass_forward_predict` on all elements and then returns the resulting prediction.
# - When calling `train`, the pipeline trains each learner on the instance, as `pass_forward` does on all elements. It reuses the work done to predict, as the next point says.
# - Each instance is processed once. The pipeline remembers what it did to predict for an instance, and `train` reuses it. So each transformer transforms an instance once, and each drift detector sees it once. The pipeline recognises an instance by its feature values, so the label can arrive later, on a different object. After a custom pipeline element, the rest of the pipeline sees the instance again when it trains. See `BasePipeline` for the details.
#
# Creating a pipeline consists of the following steps:
#
# 1. Create a stream instance
# 2. Initialize the transformers
# 3. Initialize the learner
# 4. Create the pipeline. Here, we use a `ClassifierPipeline`
# 5. Add the transformers and the classifier
# 6. Use the pipeline the same way as any other learner.

# %%
from moa.streams.filters import AddNoiseFilter, NormalisationFilter

from capymoa.stream.preprocessing import ClassifierPipeline, MOATransformer

elec_stream = Electricity()

# Creating the transformers
normalisation_transformer = MOATransformer(
    schema=elec_stream.get_schema(), moa_filter=NormalisationFilter()
)
add_noise_transformer = MOATransformer(
    schema=normalisation_transformer.get_schema(), moa_filter=AddNoiseFilter()
)

# Creating a learner
ob_learner = OnlineBagging(schema=add_noise_transformer.get_schema(), ensemble_size=5)

# Creating and populating the pipeline
pipeline = (
    ClassifierPipeline()
    .add_transformer(normalisation_transformer)
    .add_transformer(add_noise_transformer)
    .add_classifier(ob_learner)
)

# Creating the evaluator
ob_evaluator = ClassificationEvaluator(schema=elec_stream.get_schema())

while elec_stream.has_more_instances():
    instance = elec_stream.next_instance()
    prediction = pipeline.predict(instance)
    ob_evaluator.update(instance.y_index, prediction)
    pipeline.train(instance)

ob_evaluator.accuracy()

# %% [markdown]
# We can also get a textual representation of the pipeline:

# %%
str(pipeline)

# %% [markdown]
# In a notebook, a pipeline left as the last line of a cell draws as a diagram.
# Each step shows the schema it works on. Click a learner to see its parameters.

# %%
pipeline

# %% [markdown]
# ### Alternative syntax
#
# * An alternative syntax to define the pipeline is shown below.
# * Since the pipeline behaves like a learner, it can be used with high-level evaluation functions like `evaluate_classifier`.

# %%
from capymoa.classifier import AdaptiveRandomForestClassifier
from capymoa.classifier import evaluate_classifier
from capymoa.evaluation.plot import plot_windowed_results
from capymoa.stream.preprocessing import (
    ClassifierPipelineElement,
    TransformerPipelineElement,
)

elec_stream = Electricity()

# Creating a transformer
normalisation_transformer = MOATransformer(
    schema=elec_stream.get_schema(), moa_filter=NormalisationFilter()
)

# Creating an ARF classifier as a baseline
arf = AdaptiveRandomForestClassifier(
    schema=normalisation_transformer.get_schema(), ensemble_size=5
)

# Alternative syntax.
## first create the pipeline elements
normalisation_transformer_pe = TransformerPipelineElement(normalisation_transformer)
classifier_pe = ClassifierPipelineElement(
    AdaptiveRandomForestClassifier(
        schema=add_noise_transformer.get_schema(), ensemble_size=5
    )
)
## then pass them as a list to the pipeline initialiser
pipeline_arf = ClassifierPipeline([normalisation_transformer_pe, classifier_pe])

results_arf_pipeline = evaluate_classifier(
    stream=elec_stream, learner=pipeline_arf, window_size=4500
)
results_arf_baseline = evaluate_classifier(
    stream=elec_stream, learner=arf, window_size=4500
)

print(f"{arf}: {results_arf_baseline['cumulative']['accuracy']}")
print(f"{pipeline_arf}: {results_arf_pipeline['cumulative']['accuracy']}")
plot_windowed_results(
    results_arf_pipeline, results_arf_baseline, metric="accuracy", figure_path=None
)

# %% [markdown]
# ## RegressorPipeline
#
# * The regression version of the pipeline is quite similar to the classification one.

# %%
from capymoa.datasets import Fried
from capymoa.regressor.evaluate import RegressionEvaluator
from capymoa.regressor import AdaptiveRandomForestRegressor
from capymoa.stream.preprocessing import RegressorPipeline

fried_stream = Fried()

# Creating a transformer
normalisation_transformer = MOATransformer(
    schema=fried_stream.get_schema(), moa_filter=NormalisationFilter()
)

arfreg = AdaptiveRandomForestRegressor(
    schema=normalisation_transformer.get_schema(), ensemble_size=5
)

# Creating and populating the pipeline
pipeline_arfreg = RegressorPipeline()
pipeline_arfreg.add_transformer(normalisation_transformer)
pipeline_arfreg.add_regressor(arfreg)

# Creating the evaluator
arfreg_evaluator = RegressionEvaluator(schema=fried_stream.get_schema())

while fried_stream.has_more_instances():
    instance = fried_stream.next_instance()
    prediction = pipeline_arfreg.predict(instance)
    arfreg_evaluator.update(instance.y_value, prediction)
    pipeline_arfreg.train(instance)

print(arfreg_evaluator.rmse())

# %% [markdown]
# ## Adding a drift detector to the pipeline
#
# Let us now add a change detector to the pipeline from section 2.
#
# Adding a drift detector to a pipeline requires the following steps:
# 1. Create the drift detector.
# 2. Choose what it should monitor. `capymoa.drift.monitors` supplies the common
#    choices, or you can pass your own callable taking `(instance, prediction)`.
# 3. Create and populate the pipeline.
# 4. Run the pipeline.
#
# Where you place the detector decides what it sees, because an element only
# receives what reaches it. A detector that monitors predictions has to come
# after the learner; one that monitors an input feature can go anywhere.

# %% [markdown]
# ### Monitoring classifier accuracy

# %%
from capymoa.drift.detectors import ADWIN
from capymoa.drift.monitors import prediction_is_correct

elec_stream = Electricity()

# Creating the transformers
normalisation_transformer = MOATransformer(
    schema=elec_stream.get_schema(), moa_filter=NormalisationFilter()
)
add_noise_transformer = MOATransformer(
    schema=normalisation_transformer.get_schema(), moa_filter=AddNoiseFilter()
)

# Creating a learner
ob_learner = OnlineBagging(schema=add_noise_transformer.get_schema(), ensemble_size=5)

# Creating a drift detector
drift_detector = ADWIN()

# Creating and populating the pipeline. `prediction_is_correct()` feeds the
# detector a 1 for every correct prediction and a 0 otherwise, so ADWIN watches
# the classifier's accuracy. The detector goes last, after the classifier, so
# that a prediction has been made by the time it runs.
pipeline = (
    ClassifierPipeline()
    .add_transformer(normalisation_transformer)
    .add_transformer(add_noise_transformer)
    .add_classifier(ob_learner)
    .add_drift_detector(
        drift_detector, prediction_is_correct()
    )
)

# Creating the evaluator
ob_evaluator = ClassificationEvaluator(schema=elec_stream.get_schema())

i = 0
while elec_stream.has_more_instances():
    instance = elec_stream.next_instance()
    prediction = pipeline.predict(instance)
    ob_evaluator.update(instance.y_index, prediction)
    pipeline.train(instance)
    if drift_detector.detected_change():
        print(f"Detected change at index {i}")
    i += 1

ob_evaluator.accuracy()

# %% [markdown]
# ### Monitoring drift in the first input feature
#
# `feature_value(index)` monitors one input feature instead of the model, which
# is unsupervised drift detection: it needs no prediction, so it can sit
# anywhere in the pipeline. Here it goes straight after normalisation, so it
# sees normalised values rather than raw ones -- the same index would give
# different numbers elsewhere in the pipeline.
#
# For anything these monitors do not cover, pass your own callable, or any
# object implementing `__call__(instance, prediction)`. A class monitoring the
# correlation between several features would work the same way.

# %%
from capymoa.drift.detectors import ADWIN
from capymoa.drift.monitors import feature_value

elec_stream = Electricity()

# Creating the transformers
normalisation_transformer = MOATransformer(
    schema=elec_stream.get_schema(), moa_filter=NormalisationFilter()
)
add_noise_transformer = MOATransformer(
    schema=normalisation_transformer.get_schema(), moa_filter=AddNoiseFilter()
)

# Creating a learner
ob_learner = OnlineBagging(schema=add_noise_transformer.get_schema(), ensemble_size=5)

# Creating a drift detector
drift_detector = ADWIN()

# Creating and populating the pipeline. The detector sits after normalisation
# and before the noise filter, so it monitors the normalised first feature.
pipeline = (
    ClassifierPipeline()
    .add_transformer(normalisation_transformer)
    .add_drift_detector(drift_detector, feature_value(0))
    .add_transformer(add_noise_transformer)
    .add_classifier(ob_learner)
)

# Creating the evaluator
ob_evaluator = ClassificationEvaluator(schema=elec_stream.get_schema())

i = 0
while elec_stream.has_more_instances():
    instance = elec_stream.next_instance()
    prediction = pipeline.predict(instance)
    ob_evaluator.update(instance.y_index, prediction)
    pipeline.train(instance)
    if drift_detector.detected_change():
        print(f"Detected change at index {i}")
    i += 1

ob_evaluator.accuracy()

# %% [markdown]
# ## Pipelines within pipelines
#
# The following example is based on section 4.1 and shows how one can plug together multiple pipelines.

# %%
from capymoa.drift.detectors import ADWIN

elec_stream = Electricity()

# Creating the transformers
normalisation_transformer = MOATransformer(
    schema=elec_stream.get_schema(), moa_filter=NormalisationFilter()
)
add_noise_transformer = MOATransformer(
    schema=normalisation_transformer.get_schema(), moa_filter=AddNoiseFilter()
)

# Creating a learner
ob_learner = OnlineBagging(schema=add_noise_transformer.get_schema(), ensemble_size=5)

# Creating a drift detector
drift_detector = ADWIN()


# Creating and populating the transformation pipeline
trafo_pipeline = (
    BasePipeline()
    .add_transformer(normalisation_transformer)
    .add_transformer(add_noise_transformer)
)

# Creating and populating the prediction pipeline
prediction_pipeline = ClassifierPipeline().add_classifier(ob_learner)

# Creating and populating the drift detection pipeline
drift_pipeline = BasePipeline().add_drift_detector(
    drift_detector, prediction_is_correct()
)

# Since pipelines themselves are pipeline elements, we can pass them to the initializer of an overall pipeline object
pipeline = ClassifierPipeline([trafo_pipeline, prediction_pipeline, drift_pipeline])

# An alternative syntax would be
# pipeline = (ClassifierPipeline()
#             .add_pipeline_element(trafo_pipeline)
#             .add_pipeline_element(prediction_pipeline)
#             .add_pipeline_element(drift_pipeline))

# Creating the evaluator
ob_evaluator = ClassificationEvaluator(schema=elec_stream.get_schema())

i = 0
while elec_stream.has_more_instances():
    instance = elec_stream.next_instance()
    prediction = pipeline.predict(instance)
    ob_evaluator.update(instance.y_index, prediction)
    pipeline.train(instance)
    if drift_detector.detected_change():
        print(f"Detected change at index {i}")
    i += 1

ob_evaluator.accuracy()
