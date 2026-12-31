"""Elements without a value, compared with the masked arrays that the library asdf makes."""

import asdf
import numpy as np
import pytest
import torch

import torchasdf
from test_arrays import PACKINGS, TYPES, numbers, random_index, same, write
from test_files import HEAD, tree_of


def masked(shape, dtype, seed=0, share=0.3):
    generator = np.random.default_rng(seed)
    return np.ma.array(numbers(shape, dtype, seed), mask=generator.random(shape) < share)


def same_masked(found, array):
    """Compare with a masked array of NumPy. What is behind the mask is as it is in the file."""
    assert type(found) is torchasdf.Masked
    same(found.mask, np.ma.getmaskarray(array))
    same(found.values, np.ma.getdata(array))


def part(array, index):
    """`array[index]`, which NumPy makes something else of if it is a single number."""
    return np.ma.array(array.data[index], mask=array.mask[index])


def write_with_mask(path, array, mask):
    """The library asdf refuses to write a mask with fields, but the standard allows it."""
    data = write(path, {"a": array, "mask": mask}).read_bytes()
    start, end = data.index(b"mask: !core"), data.index(b"\n...")
    lines = data[start:end].splitlines()
    path.write_bytes(data[:start].rstrip() + b"\n  " + b"\n  ".join(lines) + data[end:])
    return path


@pytest.mark.parametrize("packing", PACKINGS)
def test_masks_of_every_type(tmp_path, packing):
    tree = {name: masked((7, 11), name, i) for i, name in enumerate(TYPES)}
    file = torchasdf.open(write(tmp_path / "a.asdf", tree, packing))
    generator = np.random.default_rng(1)
    for name, array in tree.items():
        dataset = file[name]
        for _ in range(5):
            index = random_index(generator, array.shape)
            same_masked(dataset.read(index, masked=True), part(array, index))
            same(dataset.read(index, fill=1), part(array, index).filled(1))
        same(dataset.mask[...], array.mask)
        same(dataset[...], array.data)
    crops = file["<f4"].crops([[0, 1], [3, 5]], (4, 5), masked=True, fill=-1)
    wanted = np.ma.stack([tree["<f4"][:4, 1:6], tree["<f4"][3:7, 5:10]])
    same(crops.values, wanted.filled(-1))
    same(crops.mask, wanted.mask)


def test_several_at_once_and_arrays_without_a_mask(tmp_path):
    one, other = masked((5, 6), "<f4"), numbers((5, 6), "<i2")
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": one, "b": other}))
    found = file.read(["a", "b"], np.s_[1:3], masked=True)
    same_masked(found["a"], one[1:3])
    same_masked(found["b"], other[1:3])
    assert not found["b"].mask.any()
    # No element of the second one is missing, so it does not matter that its type has no such number.
    found = file.crops(["a", "b"], [[1, 2]], (2, 2), fill=np.nan)
    same(found["a"], one[None, 1:3, 2:4].filled(np.nan))
    same(found["b"], other[None, 1:3, 2:4])


def test_numbers_that_stand_for_no_value():
    text = "a: !core/ndarray-1.1.0 {{data: [{data}], mask: {mask}, datatype: {dtype}}}"

    def read(data, mask, dtype):
        return tree_of(text.format(data=data, mask=mask, dtype=dtype))["a"].read(masked=True).mask.tolist()

    assert read("1, 2, 1", "1", "int16") == [True, False, True]
    assert read("1, 2, 1", "1.0", "uint8") == [True, False, True]
    assert read("1, 2, 1", "1.5", "int64") == [False, False, False]
    assert read("1, 2, 1", "-1", "uint32") == [False, False, False]
    assert read("true, false", "true", "bool8") == [True, False]
    assert read(".nan, 1, -.inf", ".nan", "float32") == [True, False, False]
    assert read(".nan, 1, -.inf", "-.inf", "float64") == [False, False, True]
    assert read(".nan, 0, -0.0, 1", "0", "float16") == [False, True, True, False]
    assert read(".nan, 0, -0.0, 1", ".nan", "float16") == [True, False, False, False]
    # The number that is nearest in the type of the array.
    assert read("0.1, 0.2", "0.1", "float32") == [True, False]
    number = "!core/complex-1.0.0 1-2j"
    assert read(f"{number}, 1", number, "complex64") == [True, False]
    assert read(f"{number}, 1", "1", "complex128") == [False, True]
    assert read("1, null, 3", "3", "int32") == [False, False, True]
    assert read("1, null, 3", "null", "int32") == [False, True, False]
    assert read("1, null, 3", "~", "float64") == [False, True, False]


def test_masks_with_fewer_axes():
    array = numbers((4, 5, 3), "<f4").tolist()
    generator = np.random.default_rng(0)
    for shape in ((3,), (5, 1), (4, 1, 3), (1, 5, 1), (1,), (), (4, 5, 3), (1, 1, 1)):
        mask = generator.random(shape) < 0.5
        text = f"data: {str(mask.tolist()).lower()}, datatype: bool8, shape: {list(shape)}"
        file = tree_of(
            f"a: !core/ndarray-1.1.0 {{data: {array}, datatype: float32, mask: !core/ndarray-1.1.0 {{{text}}}}}"
        )
        wanted = np.broadcast_to(mask, (4, 5, 3))
        for _ in range(20):
            index = random_index(generator, (4, 5, 3))
            same(file["a"].read(index, masked=True).mask, wanted[index])
        same(
            file["a"].crops([[0, 1], [2, 3]], (2, 2), masked=True).mask,
            np.stack([wanted[:2, 1:3], wanted[2:4, 3:5]]),
        )
        same(file["a"].read([3, 1, 2, 3], masked=True).mask, wanted[[3, 1, 2, 3]])
    for shape in ("[2]", "[5]", "[4, 5]", "[1, 4, 5, 3]"):
        zeros = np.zeros([int(part) for part in shape[1:-1].split(",")], int).tolist()
        file = tree_of(
            f"a: !core/ndarray-1.1.0 {{data: {array}, mask: !core/ndarray-1.1.0 {{data: {zeros}, shape: {shape}}}}}"
        )
        file["a"][...]
        with pytest.raises((ValueError, OSError)):
            file["a"].read(masked=True)


def test_a_mask_is_anything_but_zero():
    for dtype, zeros, others in (
        ("float32", "0.0, -0.0", "1.0e-40, .nan"),
        ("int16", "0, 0", "256, -1"),
        ("complex128", "!core/complex-1.0.0 0-0j", "!core/complex-1.0.0 1j"),
    ):
        count = [part.count(",") + 1 for part in (zeros, others)]
        file = tree_of(
            f"a: !core/ndarray-1.1.0 {{data: {[1] * sum(count)}, "
            f"mask: !core/ndarray-1.1.0 {{data: [{zeros}, {others}], datatype: {dtype}}}}}"
        )
        assert file["a"].read(masked=True).mask.tolist() == [False] * count[0] + [True] * count[1]


def test_records(tmp_path):
    dtype = [("x", "<f8"), ("y", ">i2", (3,)), ("z", [("a", "u1"), ("b", "U4")])]
    array = np.ma.zeros((6,), dtype)
    array["x"] = numbers((6,), "<f8")
    array["y"] = numbers((6, 3), ">i2")
    array["z"]["b"] = ["a", "bc", "", "defg", "ü", "f"]
    generator = np.random.default_rng(0)
    array.mask["x"] = generator.random(6) < 0.5
    array.mask["y"] = generator.random((6, 3)) < 0.5
    array.mask["z"]["b"] = generator.random(6) < 0.5
    file = torchasdf.open(write_with_mask(tmp_path / "a.asdf", array.data, array.mask))
    found = file["a"].read(np.s_[1:5], masked=True)
    same(found["x"].values, array.data["x"][1:5])
    same(found["x"].mask, array.mask["x"][1:5])
    same(found["y"].mask, array.mask["y"][1:5])
    same(found["z"]["b"].mask, array.mask["z"]["b"][1:5])
    assert found["z"]["b"].values == ["bc", "", "defg", "ü"]
    same(file["a"]["y"].read(np.s_[2:, 1], masked=True).mask, array.mask["y"][2:, 1])
    same(file["a"]["y"].read(fill=7), array["y"].filled(7))
    same(file["a"]["y"].mask[...], array.mask["y"])
    # A mask can also say something about whole records.
    whole = np.array([True, False, False, True, True, False])
    found = torchasdf.open(write_with_mask(tmp_path / "b.asdf", array.data, whole))["a"].read(masked=True)
    same(found["x"].mask, whole)
    same(found["y"].mask, np.repeat(whole[:, None], 3, 1))


def test_what_fill_can_be(tmp_path):
    array = masked((50,), "<i2")
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": array, "t": np.ma.array(["a", "b"], mask=[0, 1])}))
    for fill in (3, 3.0, np.int64(3), np.float32(3), torch.tensor(3), True):
        if isinstance(fill, float | np.floating):
            with pytest.raises(ValueError):
                file["a"].read(fill=fill)
        else:
            same(file["a"].read(fill=fill), array.filled(int(fill)))
    for fill in (1 << 15, 1 << 100, 1j, np.nan):
        with pytest.raises(ValueError):
            file["a"].read(fill=fill)
    for fill in ("a", [1], None.__class__):
        with pytest.raises((TypeError, ValueError)):
            file["a"].read(fill=fill)
    with pytest.raises(ValueError):
        file["t"].read(fill=1)
    assert file["t"].read(masked=True).values == ["a", "b"]


def test_other_libraries(tmp_path):
    array = masked((50, 4), "<f4")
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": array}), library="numpy")
    found = file["a"].read(masked=True)
    assert type(found.mask) is np.ndarray
    same_masked(found, array)
    jax = pytest.importorskip("jax")
    found = file["a"].read(masked=True, library="jax")
    assert isinstance(found.mask, jax.Array)
    same_masked(found, array)
    # A pair of arrays goes through functions of JAX.
    total = jax.jit(lambda part: jax.numpy.where(part.mask, 0, part.values).sum())(found)
    assert np.isclose(total, array.sum())


def test_gradients(tmp_path):
    """What has no value adds nothing to them, and what was learned goes to a file."""
    array = masked((50, 4), "<f4")
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": array}))
    values, mask = file["a"].read(masked=True)
    (torch.where(mask, 0, values.requires_grad_()) ** 2).sum().backward()
    wanted = np.where(array.mask, 0, 2 * array.data)
    np.testing.assert_array_equal(values.grad.numpy(), wanted)
    torchasdf.write(tmp_path / "b.asdf", {"a": torchasdf.Masked(values, mask), "grad": values.grad})
    learned = torchasdf.open(tmp_path / "b.asdf", "jax")
    np.testing.assert_array_equal(learned["grad"][...], wanted)
    jax = pytest.importorskip("jax")
    values, mask = learned["a"].read(masked=True)
    made = jax.grad(lambda values: (jax.numpy.where(mask, 0, values) ** 2).sum())(values)
    np.testing.assert_array_equal(made, wanted)


def test_as_the_library_asdf_has_them(tmp_path):
    """Numbers for no value, and `null` in a list, are things that others write."""
    text = """
a: !core/ndarray-1.1.0 {source: 0, datatype: int32, byteorder: little, shape: [6], mask: 3}
b: !core/ndarray-1.1.0 [[1, null], [3, 4]]
c: !core/ndarray-1.1.0 [1.5, null, 2.5]
"""
    block = np.array([1, 3, 2, 3, 5, 6], "<i4").tobytes()
    head = b"\xd3BLK\x00\x30" + bytes(8) + 3 * len(block).to_bytes(8, "big") + bytes(16)
    path = tmp_path / "a.asdf"
    path.write_bytes(HEAD.replace(b"1.5.0", b"1.6.0") + text.encode() + b"...\n" + head + block)
    file = torchasdf.open(path)
    with asdf.open(path) as other:
        for name in "abc":
            wanted = np.ma.asarray(other[name][...])
            found = file[name].read(masked=True)
            same(found.mask, np.ma.getmaskarray(wanted))
            # The library asdf makes objects of a list with `null`.
            wanted = wanted.filled(0).astype({"a": "i4", "b": "i8", "c": "f8"}[name])
            same(file[name].read(fill=0), wanted)
