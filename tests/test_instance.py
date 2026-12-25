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
from capymoa.core._instance import _MISSING_NOMINAL_VALUES
from capymoa.stream import CSVStream, NumpyStream, Schema, stream_from_file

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


@pytest.mark.parametrize(
    "values",
    [
        ["0", "1"],
        ["1", "2"],
        ["1", "0"],
        ["10", "20"],
        ["0", "1", "3"],
        ["-1", "0", "1"],
        ["01", "1"],
        ["x", "1", "5"],
    ],
)
def test_from_csv_row_reads_a_declared_number_by_its_value(values):
    schema = Schema.from_custom(
        ["f", "class"], "class", categories={"f": values, "class": values}
    )
    for index, value in enumerate(values):
        instance = LabeledInstance.from_csv_row(schema, [value, value])
        assert instance.x[0] == index
        assert (instance.y_index, instance.y_label) == (index, value)


@pytest.mark.parametrize(
    ("values", "value"),
    [
        (["1", "2"], "0"),
        (["1", "2"], "3"),
        (["1", "2"], "01"),
        (["10", "20"], "1"),
        (["1.0", "2.0"], "1"),
        (["-1", "-2"], "1"),
        (["x", "1", "5"], "0"),
    ],
)
def test_from_csv_row_has_no_index_if_a_value_is_a_number(values, value):
    """An index here would be a wrong label without an error."""
    schema = Schema.from_custom(["f", "class"], "class", categories={"class": values})
    with pytest.raises(ValueError, match=f"'{value}' for attribute 'class'") as error:
        LabeledInstance.from_csv_row(schema, ["0", value])
    assert "index" not in str(error.value)


def test_stream_from_file_labels_from_one_with_a_missing_label(tmp_path):
    """Pandas reads 1.0 and 2.0 here, the file has "1" and "2"."""
    path = tmp_path / "labels.csv"
    path.write_text("f,class\n0,1\n1,2\n2,?\n")
    stream = stream_from_file(path, target_type="categorical")
    assert stream.get_schema().get_label_values() == ["1", "2"]
    assert [instance.y_index for instance in stream] == [0, 1, -1]
    stream.restart()
    assert [instance.y_label for instance in stream] == ["1", "2", None]


@pytest.mark.parametrize("values", [["0", "1"], ["1", "2", "3"], ["-1", "1"]])
def test_stream_from_file_reads_the_same_labels_from_csv_and_arff(tmp_path, values):
    rows = "".join(f"0.5,{value}\n" for value in reversed(values))
    csv, arff = tmp_path / "data.csv", tmp_path / "data.arff"
    csv.write_text("f,class\n" + rows)
    arff.write_text(
        "@relation data\n@attribute f numeric\n"
        f"@attribute class {{{','.join(values)}}}\n@data\n{rows}"
    )
    from_csv, from_arff = (
        [(i.y_index, i.y_label) for i in stream_from_file(p, target_type="categorical")]
        for p in (csv, arff)
    )
    assert from_csv == from_arff
    assert from_csv == list(reversed(list(enumerate(values))))


@pytest.mark.parametrize(
    ("labels", "categories"),
    [
        (["true", "false"], ["false", "true"]),
        (["true", "?", "false"], ["false", "true"]),
        (["0.10", "0.20"], ["0.10", "0.20"]),
        (["1e3", "2.5"], ["2.5", "1e3"]),
    ],
)
def test_stream_from_file_keeps_the_text_of_labels(tmp_path, labels, categories):
    """Pandas changes these values, so the second reading did not find them."""
    path = tmp_path / "labels.csv"
    path.write_text("f,class\n" + "".join(f"0,{label}\n" for label in labels))
    stream = stream_from_file(path, target_type="categorical")
    assert stream.get_schema().get_label_values() == categories
    read = [instance.y_label for instance in stream]
    assert read == [None if label == "?" else label for label in labels]


def test_stream_from_file_sorts_number_labels_by_value(tmp_path):
    path = tmp_path / "labels.csv"
    labels = [str(i) for i in range(11)]
    path.write_text("f,class\n" + "".join(f"0,{label}\n" for label in labels))
    stream = stream_from_file(path, target_type="categorical")
    assert stream.get_schema().get_label_values() == labels
    assert [instance.y_label for instance in stream] == labels


def test_stream_from_file_reads_a_true_false_feature(tmp_path):
    path = tmp_path / "feature.csv"
    path.write_text("f,class\ntrue,yes\nfalse,no\n")
    assert [i.x[0] for i in stream_from_file(path)] == [1, 0]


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


@pytest.mark.parametrize("missing", ["", "NA", "NaN", "None"])
def test_from_csv_row_reads_missing_markers_in_a_nominal_column(missing):
    schema = _weather_schema()
    before = str(schema)
    instance = LabeledInstance.from_csv_row(schema, ["20", "0.5", missing, missing])
    assert np.isnan(instance.x[2])
    assert instance.y_index == -1
    assert str(schema) == before


def test_from_csv_row_keeps_a_declared_value_that_looks_missing():
    schema = Schema.from_custom(
        ["region", "class"],
        "class",
        categories={"region": ["EU", "NA"], "class": ["yes", "no"]},
    )
    assert LabeledInstance.from_csv_row(schema, ["NA", "yes"]).x[0] == 1


def test_missing_markers_are_those_of_pandas(tmp_path):
    """The file is read twice: by pandas for the schema, then row by row."""
    path = tmp_path / "missing.csv"
    cells = ["red", "blue", *sorted(_MISSING_NOMINAL_VALUES), "?"]
    path.write_text("f,g,class\n" + "".join(f"{c},1,yes\n" for c in cells))
    stream = stream_from_file(path, target_type="categorical")
    x = [instance.x[0] for instance in stream]
    assert x[:2] == [1, 0]
    assert np.isnan(x[2:]).all()


@pytest.mark.parametrize("y", [[1, 2, 1], [0, 2, 2]])
def test_numpy_stream_explains_labels_that_are_not_indexes(y):
    with pytest.raises(ValueError, match=r"from 0 to 1, but got 2.*0\.16.*np\.unique"):
        NumpyStream(np.zeros((3, 2)), np.array(y))


@pytest.mark.parametrize("missing", [-1, np.nan])
def test_numpy_stream_missing_label_is_not_a_class(missing):
    stream = NumpyStream(np.zeros((3, 2)), np.array([0, 1, missing]))
    assert stream.get_schema().get_num_classes() == 2
    assert [instance.y_index for instance in stream] == [0, 1, -1]
    with pytest.raises(ValueError, match="from 0 to 1, but got 2"):
        NumpyStream(np.zeros((3, 2)), np.array([1, 2, missing]))


@pytest.mark.parametrize("label", [0.7, -1.1, np.inf])
def test_labels_must_be_whole_numbers(label):
    with pytest.raises(ValueError, match="must be whole numbers.*'numeric'"):
        NumpyStream(np.zeros((2, 2)), np.array([0, label]))
    with pytest.raises(ValueError, match="must be a whole number"):
        LabeledInstance.from_array(_weather_schema(), np.zeros(3), label)
    assert LabeledInstance.from_array(_weather_schema(), np.zeros(3), 1.0).y_index == 1


def test_numpy_stream_accepts_indexes():
    x = np.zeros((3, 2))
    # The conversion that the error suggests
    y = np.unique(np.array([1, 2, 1]), return_inverse=True)[1]
    assert [i.y_index for i in NumpyStream(x, y)] == [0, 1, 0]
    regression = NumpyStream(x, np.array([5.0, 7.0, 9.0]), target_type="numeric")
    assert [i.y_value for i in regression] == [5.0, 7.0, 9.0]
