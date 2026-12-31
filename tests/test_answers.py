import numpy as np
import pytest

from io_harness.answers import Parts, difference, load, plain, save
from io_harness.fits import reference


def compare(expected, got, rule="exact"):
    return difference(plain(expected), plain(got), rule)


def test_equal_answers_of_different_kinds():
    assert compare(np.arange(3), np.arange(3)) is None
    assert compare({"a": [np.ones(2), "x"]}, {"a": (np.ones(2), "x")}) is None


def test_nan_is_nan_but_zeros_have_a_sign():
    assert compare(np.array([np.nan, 1]), np.array([-np.nan, 1])) is None
    assert "differ" in compare(np.array([0.0]), np.array([-0.0]))


def test_names_the_first_difference():
    a = np.zeros((3, 4))
    b = a.copy()
    b[1, 2] = b[2, 0] = 1
    assert "2 of 12 differ, the first at (1, 2): 1.0 instead of 0.0" in compare(a, b)


@pytest.mark.parametrize(
    ("got", "what"),
    [
        (np.zeros(3, "f8"), "float64 instead of float32, but the same numbers"),
        (np.ones(3, "f8"), "float64 instead of float32"),
        (np.zeros(4, "f4"), "shape (4,) instead of (3,)"),
    ],
)
def test_type_and_shape_count(got, what):
    assert compare(np.zeros(3, "f4"), got).endswith(what)


def test_missing_and_additional_parts():
    assert compare({"a": 1, "b": 2}, {"a": 1, "c": 2})


def test_rules():
    a = np.array([1.0, 2.0])
    assert compare(a, a + 1e-3, 0.01) is None
    assert compare(a, a + 1e-3, 1e-4)
    assert compare(a, a.astype("f4"), "values") is None
    assert compare(a, a.astype("i2"), "values") is None
    assert compare(a + 0.1, (a + 0.1).astype("f4"), "values")
    assert compare(a + 0.1, (a + 0.1).astype("f4"), "close") is None


def test_the_order_of_names():
    one, other = {"a": 1, "b": {"c": 2, "d": 3}}, {"b": {"d": 3, "c": 2}, "a": 1}
    assert compare(one, other, "named") is None
    assert "keys" in compare(one, other)
    assert "b/c" in compare(one, {"b": {"d": 3, "c": 4}, "a": 1}, "named")


def test_answers_survive_a_file(tmp_path):
    answer = {"a": [np.arange(3), np.array(["x", "yz"])], "b": Parts(lengths=np.array([1, 2])), "c": [1, None, True]}
    save(tmp_path / "answer.npz", answer)
    assert difference(plain(answer), load(tmp_path / "answer.npz"), "exact") is None


def test_near_is_for_statistics():
    truth = {"mean": 1000.0, "pixels": np.array([0.0, 1.0, 5000.0], "f4")}
    good = {"mean": 1000.001, "pixels": np.array([5e-6, 1.000005, 5000.01], "f4")}
    assert compare(truth, good, "near") is None
    assert "mean" in compare(truth, good | {"mean": 1000.1}, "near")
    assert "pixels" in compare(truth, good | {"pixels": truth["pixels"] + np.float32(0.001)}, "near")
    assert "float64" in compare(truth, good | {"pixels": good["pixels"].astype("f8")}, "near")


def test_near_is_not_for_whole_numbers():
    stars = {"brightest": 4_655_268_739_567_572_864, "stars": np.array([1, 5_523_087_153_914_450_816])}
    assert compare(stars, dict(stars), "near") is None
    assert "brightest" in compare(stars, stars | {"brightest": stars["brightest"] + 1}, "near")
    assert "1 of 2" in compare(stars, stars | {"stars": stars["stars"] + [0, 1]}, "near")


def test_images_turned_at_random_are_the_same():
    images = np.random.default_rng(1).normal(size=(3, 1, 8, 8))
    turned = np.stack([np.rot90(images[0], 3, (1, 2)), images[1][:, ::-1], np.swapaxes(images[2], 1, 2)])
    assert (reference.unturned(turned) == reference.unturned(images)).all()
    assert (reference.unturned(turned + 1) != reference.unturned(images)).any()
