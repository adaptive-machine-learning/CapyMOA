Migration Guide
===============

This page covers breaking changes that need code edits. For all other changes,
see the `GitHub changelog
<https://github.com/adaptive-machine-learning/CapyMOA/releases>`__.

v0.16 Instances Are Checked Against Their Schema
------------------------------------------------

Before, an instance that did not fit its schema was accepted and could give wrong
results. Now it raises a ``ValueError`` that says what is wrong:

* **Class labels in** :class:`~capymoa.stream.NumpyStream` must go from 0 to the
  number of classes minus 1. Labels such as 1 and 2 used to be read as the wrong
  class. If no label is missing, convert them with
  ``y = np.unique(y, return_inverse=True)[1]``. Labels that are not whole numbers
  are an error, and the missing label ``-1`` no longer counts as a class.
* **Arrays** given to ``from_array`` must have one value for each feature, and the
  class index must be in the schema.
* **CSV rows** must have one value for each column. An unknown nominal value or
  class label is an error, and is no longer added to the schema. In a nominal
  column, an empty cell or ``NA`` is now a missing value, like ``?``.
* **Numbers in a nominal CSV column** are read as the value with that name. Before,
  they were always read as an index, so with the classes 1 and 2 the label 1 was
  read as 2. An index still works if no category is a number. If you use indexes
  with categories such as ``["10", "20"]`` or ``["1", "0"]``, write the category
  itself in the file. With ``["10", "20"]`` an index is now an error, but with
  ``["1", "0"]`` it is read as the category with that name.
* **Class labels from** :func:`~capymoa.stream.stream_from_file` are the text in
  the CSV file. Before, the labels 1 and 2 were named ``1.0`` and ``2.0`` if one
  label was missing.

v0.16 Migrating to Results Dicts
--------------------------------

Results are now typed dictionaries. Every ``evaluate_*`` function returns a
plain :class:`dict`. Each domain has its own result type, for example
:class:`~capymoa.classifier.evaluate.ClassifierResults`. Read a metric with a
key, such as ``results["cumulative"]["accuracy"]``, instead of a method.

Breaking changes
~~~~~~~~~~~~~~~~

* **Positional arguments.** :func:`~capymoa.evaluation.prequential_evaluation`
  takes ``stream`` and ``learner`` by position. All other arguments must be
  keywords. Calls such as ``prequential_evaluation(stream, learner, 1000)``
  now raise ``TypeError``. Use ``max_instances=1000``.
* **Results are dicts.** The old ``PrequentialResults`` object is gone. Use
  keys and item access, not methods.
* **Windowed per-class metrics moved.** Columns such as ``precision_0`` are no
  longer in the windowed results. ``results["windowed_per_class"]`` holds them
  instead, with one row per window and class. ``pd.DataFrame`` turns it into a
  long table with ``instances``, ``label``, ``precision``, ``recall`` and
  ``f1_score`` columns.
* **Whole-stream metrics moved** under ``results["cumulative"]``, for example
  ``results["cumulative"]["accuracy"]``. Per-class metrics are in
  ``results["cumulative_per_class"]``, like ``windowed_per_class``.
* **Prediction interval** ``mae`` **and** ``rmse`` **change.** In 0.15, the
  whole-stream values were wrong. This was a bug in MOA's
  ``BasicPredictionIntervalEvaluator``. The new MOA fixes it, so the values
  now score the point prediction. Expect different numbers than 0.15.
  Interval results no longer have ``r2`` and ``adjusted_r2``, and the windowed
  results no longer have ``rmae`` and ``rrmse``.
* **ROC AUC is not available in classification evaluation.** In 0.15,
  classification results always had ``roc_auc`` for a stream with two classes.
  MOA keeps one score per instance for it, so memory grew with the stream and
  the run time grew faster than the stream. The windowed value was the value of
  the whole stream up to each window, not of the window.
  :func:`~capymoa.classifier.evaluate_classifier` and
  :func:`~capymoa.ssl.evaluate_ssl` no longer report ``roc_auc``. The
  ``roc_auc()`` method of the classification evaluators raises an error, and
  the evaluators refuse a MOA evaluator that has ``rocAucOption`` set. The
  metric will come back when MOA can compute it without these costs. Until
  then, keep the scores from ``predict_proba`` in your own loop and give them
  to ``sklearn.metrics.roc_auc_score``.
* **Plot helpers moved** to the domain modules, see the table below.
  ``write_to_file`` is gone. Results are plain dicts, so save them with
  :mod:`pickle`.

New metrics
~~~~~~~~~~~

* Classifiers and SSL learners: ``precision_macro``, ``recall_macro`` and
  ``f1_score_macro``, the mean over the classes. Also ``windowed_per_class``.
* Regressors: ``rrmse``.
* Anomaly detectors: ``accuracy``, ``kappa``, ``kappa_m``, ``recall``,
  ``g_mean`` and ``pos_neg_ratio``. The windowed results also have
  ``periodical_auc``.
* SSL with the Java loop: ``pseudo_label_accuracy``. The Python loop does not
  make pseudo labels, so this key is absent there.
* :func:`~capymoa.uncertainty.evaluate_uncertainty` and
  :func:`~capymoa.anomaly.evaluate_anomaly` accept ``optimise`` and
  ``batch_size``. Before, ``prequential_evaluation`` raised ``TypeError`` for
  these arguments on those learners.

Migration guide
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Before (0.15 and earlier)
     - Now (0.16)
   * - ``prequential_evaluation(stream, learner, 1000)``
     - ``prequential_evaluation(stream, learner, max_instances=1000)``
   * - ``prequential_ssl_evaluation(stream, learner, ...)``
     - :func:`capymoa.ssl.evaluate_ssl` (same arguments)
   * - ``prequential_evaluation_anomaly(stream, learner, ...)``
     - :func:`capymoa.anomaly.evaluate_anomaly` (same arguments)
   * - ``prequential_evaluation_multiple_learners(stream, learners)``
     - :func:`capymoa.classifier.evaluate_classifier` with a mapping of
       learners. Use :func:`capymoa.regressor.evaluate_regressor` for
       regressors.
   * - ``ocl_train_eval_loop(learner, train, test, ...)``
     - :func:`capymoa.ocl.evaluate_ocl` (same arguments). It returns an
       ``OCLResults`` dict, not ``OCLMetrics``.
   * - ``results.cumulative.accuracy()``
     - ``results["cumulative"]["accuracy"]``
   * - ``results.windowed.accuracy()``
     - ``results["windowed"]["accuracy"]``
   * - ``results.wallclock()``, ``results.cpu_time()``
     - ``results["wallclock"]``, ``results["cpu_time"]``
   * - ``results.ground_truth_y()``
     - ``results["y_true"]``. Set ``store_y=True``.
   * - ``results.predictions()``
     - ``results["y_pred"]``. Set ``store_predictions=True``.
   * - ``results.other_metrics()``
     - The keys themselves, for example ``results["unlabeled"]`` for SSL.
   * - ``results.metrics_per_window()``
     - ``pd.DataFrame(results["windowed"])``. Per-class columns such as
       ``precision_0`` are in ``pd.DataFrame(results["windowed_per_class"])``.
   * - ``results.write_to_file(path)``
     - ``pickle.dump(results, file)``. Results are plain dicts.
   * - ``capymoa.evaluation.ClassificationEvaluator``, ``ClassificationWindowedEvaluator``
     - :mod:`capymoa.classifier.evaluate`
   * - ``capymoa.evaluation.RegressionEvaluator``, ``RegressionWindowedEvaluator``
     - :mod:`capymoa.regressor.evaluate`
   * - ``capymoa.evaluation.PredictionIntervalEvaluator``, ``PredictionIntervalWindowedEvaluator``
     - :mod:`capymoa.uncertainty.evaluate`
   * - ``capymoa.evaluation.AnomalyDetectionEvaluator``
     - :mod:`capymoa.anomaly.evaluate`
   * - ``capymoa.evaluation.ClusteringEvaluator``
     - :mod:`capymoa.cluster.evaluate`
   * - ``capymoa.evaluation.visualization.plot_windowed_results``
     - :func:`capymoa.evaluation.plot.plot_windowed_results`
   * - ``capymoa.evaluation.visualization.plot_regression_results``, ``plot_predictions_vs_ground_truth``
     - :mod:`capymoa.regressor.plot`
   * - ``capymoa.evaluation.visualization.plot_prediction_interval``
     - :mod:`capymoa.uncertainty.plot`
   * - ``capymoa.evaluation.visualization.plot_clustering_state``, ``plot_clustering_evolution``
     - :mod:`capymoa.cluster.plot`
