"""Verify CapyMOA reads MOA instances correctly regardless of Dense vs Sparse storage.

CapyMOA never constructs a ``SparseInstance`` itself, but a MOA stream can hand one
back (e.g. an ARFF file using sparse row syntax, see ``test_stream.py``). These tests
construct matching ``DenseInstance``/``SparseInstance`` objects directly and confirm
``Instance``/``LabeledInstance``/``RegressionInstance`` extract the same values from
both, since CapyMOA passes the underlying MOA instance through unchanged.
"""

import io

import numpy as np
import pytest
from com.yahoo.labs.samoa.instances import DenseInstance, SparseInstance
from jpype import JArray, JDouble, JInt
from moa.core import InstanceExample

from capymoa.core import Instance, LabeledInstance, RegressionInstance
from capymoa.stream import CSVStream, Schema, stream_from_file

# Logical row shared by both representations: f1=1.1, f2=0.0, f3=2.0, target=<last>.
# f2 is deliberately 0.0 so the sparse instance can omit it and still be genuinely
# sparse (fewer stored values than attributes), not just a relabelled dense instance.
F_VALUES = [1.1, 0.0, 2.0]


def _dense_instance(header, class_value: float) -> DenseInstance:
    values = JArray(JDouble)([*F_VALUES, class_value])
    instance = DenseInstance(1.0, values)
    instance.setDataset(header)
    return instance


def _sparse_instance(header, class_value: float) -> SparseInstance:
    # Omit index 1 (f2 == 0.0): only 3 of 4 attributes are explicitly stored.
    values = JArray(JDouble)([F_VALUES[0], F_VALUES[2], class_value])
    indices = JArray(JInt)([0, 2, 3])
    instance = SparseInstance(1.0, values, indices, 4)
    instance.setDataset(header)
    assert instance.numValues() < instance.numAttributes(), (
        "test setup bug: instance is not actually sparse"
    )
    return instance


def test_dense_and_sparse_instance_agree_classification():
    schema = Schema.from_custom(
        features=["f1", "f2", "f3", "class"],
        target="class",
        categories={"class": ["yes", "no"]},
        name="instance-representation-test",
    )
    header = schema.get_moa_header()
    class_value = 1.0  # "no"

    dense = _dense_instance(header, class_value)
    sparse = _sparse_instance(header, class_value)

    for raw_instance in (dense, sparse):
        instance = LabeledInstance.from_java_instance(
            schema, InstanceExample(raw_instance)
        )
        assert np.allclose(instance.x, F_VALUES)
        assert instance.y_index == 1
        assert instance.y_label == "no"
        assert instance.java_instance.getData().weight() == 1.0


def test_dense_and_sparse_instance_agree_regression():
    schema = Schema.from_custom(
        features=["f1", "f2", "f3", "target"],
        target="target",
        name="instance-representation-test-regression",
    )
    header = schema.get_moa_header()
    class_value = 42.5

    dense = _dense_instance(header, class_value)
    sparse = _sparse_instance(header, class_value)

    for raw_instance in (dense, sparse):
        instance = RegressionInstance.from_java_instance(
            schema, InstanceExample(raw_instance)
        )
        assert np.allclose(instance.x, F_VALUES)
        assert instance.y_value == class_value


def _weather_schema() -> Schema:
    return Schema.from_custom(
        features=["t", "h", "season", "class"],
        target="class",
        categories={"season": ["summer", "winter"], "class": ["yes", "no"]},
    )


@pytest.mark.parametrize("values", [[20.0, 0.5], [20.0, 0.5, 0.0, 7.0], [[1, 2, 3]]])
def test_from_array_checks_the_number_of_features(values):
    schema = _weather_schema()
    regression = Schema.from_custom(["a", "b", "c", "target"], "target")
    x = np.array(values)
    message = "Expected a feature vector with 3 values"

    with pytest.raises(ValueError, match=message):
        Instance.from_array(schema, x)
    with pytest.raises(ValueError, match=message):
        LabeledInstance.from_array(schema, x, 0)
    with pytest.raises(ValueError, match=message):
        RegressionInstance.from_array(regression, x, 0.5)


@pytest.mark.parametrize("y_index", [2, 5, -2])
def test_from_array_checks_the_class_index(y_index):
    with pytest.raises(ValueError, match=f"from 0 to 1.*got {y_index}"):
        LabeledInstance.from_array(_weather_schema(), np.zeros(3), y_index)


@pytest.mark.parametrize("y_index", [-1, np.nan])
def test_from_array_accepts_a_missing_label(y_index):
    instance = LabeledInstance.from_array(_weather_schema(), np.zeros(3), y_index)
    assert instance.y_index == -1
    assert instance.java_instance.getData().classIsMissing()


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (["20", "0.5", "autumn", "yes"], "'autumn' for attribute 'season'.*'summer'"),
        (["20", "0.5", "summer", "yess"], "'yess' for attribute 'class'.*'yes', 'no'"),
        (["20", "0.5", "7", "yes"], "'7' for attribute 'season'.*from 0 to 1"),
        (["20", "0.5", "summer", "7"], "'7' for attribute 'class'.*from 0 to 1"),
        (["20", "0.5", "", "yes"], "'' for attribute 'season'"),
        (["20", "0.5"], "Expected 4 values.*got 2"),
        (["20", "0.5", "summer", "yes", "1"], "Expected 4 values.*got 5"),
    ],
)
def test_from_csv_row_rejects_a_bad_row(row, message):
    schema = _weather_schema()
    before = str(schema)

    with pytest.raises(ValueError, match=message):
        LabeledInstance.from_csv_row(schema, row)

    assert str(schema) == before


def test_from_csv_row_accepts_indexes_and_missing_values():
    schema = _weather_schema()

    by_index = LabeledInstance.from_csv_row(schema, ["20", "?", "1", "0"])
    assert np.array_equal(by_index.x, [20.0, np.nan, 1.0], equal_nan=True)
    assert by_index.y_label == "yes"

    missing = LabeledInstance.from_csv_row(schema, ["?", "?", "?", "?"])
    assert np.isnan(missing.x).all()
    assert missing.y_index == -1


def test_from_csv_row_keeps_digit_labels_that_start_at_one():
    """Some built-in CSV files have the labels 1..k. The digit is still used as
    the index, so the last label is out of range, but the row can be read."""
    schema = Schema.from_custom(
        ["f", "class"], "class", categories={"class": ["1", "2"]}
    )
    assert LabeledInstance.from_csv_row(schema, ["0", "1"]).y_index == 1
    assert LabeledInstance.from_csv_row(schema, ["0", "2"]).y_index == 2
    with pytest.raises(ValueError, match="'3' for attribute 'class'"):
        LabeledInstance.from_csv_row(schema, ["0", "3"])


def test_stream_from_file_labels_from_one_with_a_missing_label(tmp_path):
    """Pandas reads the labels as "1.0" and "2.0" here, the file has "1" and "2"."""
    path = tmp_path / "labels.csv"
    path.write_text("f,class\n0,1\n1,2\n2,?\n")
    stream = stream_from_file(path, target_type="categorical")
    assert [instance.y_index for instance in stream] == [1, 2, -1]


def test_csv_stream_error_names_the_line():
    stream = CSVStream(
        io.StringIO("f,class\n1,yes\n2,yes\n3,maybe\n"),
        target="class",
        categories={"class": ["yes", "no"]},
    )
    stream.next_instance()
    with pytest.raises(ValueError, match="'maybe'") as error:
        stream.next_instance()
    assert error.value.__notes__ == ["On line 4 of the CSV data."]
