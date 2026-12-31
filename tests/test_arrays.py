"""Everything that the library asdf can write is the same here."""

import importlib.util
import os
import subprocess
import sys

import asdf
import numpy as np
import pytest
import torch

import torchasdf

TYPES = [
    *("?", "i1", "u1", "<i2", ">i2", "<u2", ">u2", "<i4", ">i4", "<u4", ">u4", "<i8", ">i8", "<u8", ">u8"),
    *("<f2", ">f2", "<f4", ">f4", "<f8", ">f8", "<c8", ">c8", "<c16", ">c16"),
]
PACKINGS = [None, "zlib", "bzp2", "lz4"]
if importlib.util.find_spec("asdf_compression"):
    PACKINGS += ["lz4f", "zstd", "blsc"]


def numbers(shape, dtype, seed=0):
    generator = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return generator.integers(0, 2, shape).astype(bool)
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        return generator.integers(limits.min, limits.max, shape, dtype.newbyteorder("="), endpoint=True).astype(dtype)
    made = generator.normal(size=shape)
    return (made + 1j * generator.normal(size=shape)).astype(dtype) if dtype.kind == "c" else made.astype(dtype)


def write(path, tree, packing=None, **how):
    asdf.AsdfFile(tree).write_to(path, all_array_compression=packing, **how)
    return path


def same(one, other):
    other = np.asarray(other)
    one = one.numpy() if isinstance(one, torch.Tensor) else np.asarray(one)
    assert one.dtype == other.dtype.newbyteorder("=")
    assert one.shape == other.shape
    assert one.tobytes() == other.astype(one.dtype).tobytes()


@pytest.mark.parametrize("packing", PACKINGS)
def test_every_type_in_both_orders_of_bytes(tmp_path, packing):
    tree = {name: numbers((7, 11), name) for name in TYPES}
    file = torchasdf.open(write(tmp_path / "a.asdf", tree, packing))
    for name, array in tree.items():
        dataset = file[name]
        assert (dataset.dtype, dataset.shape) == (array.dtype.name, (7, 11))
        assert dataset.compression == packing
        same(dataset[...], array)
        same(dataset[1:6, 3], array[1:6, 3])
        same(dataset[1:6:2, 1:10:3], array[1:6:2, 1:10:3])


def random_index(generator, shape):
    index = []
    for length in shape:
        match generator.integers(5):
            case 0:
                index.append(int(generator.integers(-length, length)))
            case 1:
                index.append(slice(None))
            case _:
                start, stop = sorted(generator.integers(0, length + 1, 2))
                index.append(slice(int(start), int(stop), int(generator.choice([1, 1, 1, 2, 7]))))
    return tuple(index[: generator.integers(1, len(shape) + 1)])


def pieces_of(monkeypatch, size):
    """Let the library asdf cut LZ4 into pieces of this size."""
    from asdf import _compression

    real = _compression.compress

    def compress(fd, data, compression, config=None):
        config = {"compression_block_size": size} if compression == b"lz4" or compression == "lz4" else config
        return real(fd, data, compression, config)

    monkeypatch.setattr(_compression, "compress", compress)


@pytest.mark.parametrize("packing", PACKINGS)
@pytest.mark.parametrize("dtype", ["<f4", ">f8", "u1", "<c16"])
def test_random_parts_of_all_kinds_of_views(tmp_path, monkeypatch, packing, dtype):
    # Numbers go over the end of a piece, because its size is odd.
    pieces_of(monkeypatch, 1009)
    base = numbers((23, 19, 17), dtype, 1)
    views = {
        "plain": base,
        "columns": np.asfortranarray(base),
        "turned": base.transpose(1, 2, 0),
        "backward": base[::-1, :, ::-1],
        "gaps": base[2:20:3, 1::2, 4:9],
    }
    how = {"all_array_storage": "internal"}
    file = torchasdf.open(write(tmp_path / "a.asdf", views, packing, **how))
    if packing == "lz4":
        assert (tmp_path / "a.asdf").stat().st_size > base.nbytes  # they are random, and in many pieces
    generator = np.random.default_rng(2)
    for name, view in views.items():
        same(file[name][...], view)
        for _ in range(60):
            index = random_index(generator, view.shape)
            same(file[name][index], view[index])


@pytest.mark.parametrize("packing", [None, "lz4"])
@pytest.mark.parametrize("dtype", ["u1", ">i2", "<f4", ">c16"])
def test_long_arrays_in_another_order(tmp_path, packing, dtype):
    """They are read in the order of the file, one part after the other."""
    base = numbers((210, 230, 190), "u1", 4).astype(dtype)
    views = {str(axes): base.transpose(axes) for axes in [(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]}
    views["backward"] = base[::-1, ::2, ::-1].transpose(2, 1, 0)
    wide = numbers((3, 1_100_000), "u1", 5).astype(dtype)
    views |= {"wide": wide.T, "narrow": wide.reshape(-1, 3).T}
    file = torchasdf.open(write(tmp_path / "a.asdf", views, packing, all_array_storage="internal"))
    generator = np.random.default_rng(6)
    for name, view in views.items():
        same(file[name][...], view)
        for _ in range(6):
            index = random_index(generator, view.shape)
            same(file[name][index], view[index])


@pytest.mark.parametrize("packing", [None, "lz4"])
def test_rows_that_share_their_numbers(tmp_path, packing):
    base = numbers((40, 50), ">f4")
    windows = np.lib.stride_tricks.sliding_window_view(base, (3, 5))[:10, :12]
    views = {"windows": windows, "turned": windows.transpose(3, 1, 0, 2)}
    data = write(tmp_path / "a.asdf", {"base": base}, packing).read_bytes()
    # The library asdf would write each of them as an array of its own. One with more numbers than its block is refused.
    text = data[: data.index(b"base:")]
    for name, view in views.items():
        of = f"source: 0, datatype: float32, byteorder: big, shape: {list(view.shape)}, strides: {list(view.strides)}"
        text += f"{name}: !core/ndarray-1.1.0 {{{of}}}\n".encode()
    (tmp_path / "b.asdf").write_bytes(text + b"...\n" + data[data.index(b"\xd3BLK") :])
    file = torchasdf.open(tmp_path / "b.asdf")
    generator = np.random.default_rng(7)
    for name, view in views.items():
        same(file[name][...], view)
        for _ in range(60):
            index = random_index(generator, view.shape)
            same(file[name][index], view[index])
        starts = generator.integers(0, 2, (20, 4))
        crops = [view[tuple(slice(a, a + 2) for a in start)] for start in starts]
        same(file[name].crops(starts, (2, 2, 2, 2)), np.stack(crops))


def test_many_small_crops(tmp_path):
    """They are read together, also where an array goes backward, or has its columns one after the other."""
    cube = numbers((60, 40, 700), ">f4")
    arrays = {"a": cube, "b": cube[::-1, :, ::-2], "c": np.asfortranarray(cube)}
    file = torchasdf.open(write(tmp_path / "a.asdf", arrays))
    generator = np.random.default_rng(0)
    for name, array in arrays.items():
        for shape in [(1, 1, 1), (4, 1, 9), (60, 1, 1), (3, 40, 100)]:
            limits = [length - size + 1 for length, size in zip(array.shape, shape)]
            starts = generator.integers(0, limits, (300, 3))
            wanted = [array[a : a + shape[0], b : b + shape[1], c : c + shape[2]] for a, b, c in starts]
            same(file[name].crops(starts, shape), np.stack(wanted))


@pytest.mark.parametrize("packing", PACKINGS)
def test_a_large_image_and_its_crops(tmp_path, packing):
    image = np.arange(3000 * 2100, dtype="<i4").reshape(3000, 2100)
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": image, "b": image.astype(">f4").T}, packing))
    same(file["a"][...], image)
    same(file["b"][...], image.T.astype("<f4"))
    generator = np.random.default_rng(3)
    starts = np.stack([generator.integers(0, 3000 - 64, 50), generator.integers(0, 2100 - 32, 50)], 1)
    crops = np.stack([image[y : y + 64, x : x + 32] for y, x in starts])
    for kind in (starts, starts.tolist(), torch.tensor(starts)):
        same(file["a"].crops(kind, (64, 32)), crops)
    same(file["a"].crops([5, 2, 2999], ()), image[[5, 2, 2999]])
    same(file["a"].crops([5, 2], (7,)), np.stack([image[5:12], image[2:9]]))
    both = file.read(["a", "b"], (slice(100, 200), 7))
    same(both["a"], image[100:200, 7])
    same(both["b"], image.T.astype("<f4")[100:200, 7])


def test_lists_and_masks(tmp_path):
    table = numbers((100, 5), "f8")
    dataset = torchasdf.open(write(tmp_path / "a.asdf", {"a": table}, "lz4"))["a"]
    rows = [5, 6, 7, -1, 0, 0, 40]
    for kind in (rows, np.array(rows), torch.tensor(rows)):
        same(dataset[kind], table[rows])
        same(dataset[kind, 1:3], table[rows, 1:3])
        same(dataset[3, [4, 0]], table[3, [4, 0]])
    same(dataset[table[:, 0] > 0], table[table[:, 0] > 0])
    same(dataset[[]], table[:0])
    for wrong in ([100], [1.5], [None], ["a"]):
        with pytest.raises((IndexError, TypeError)):
            dataset[wrong]
    for wrong in ((0, 0, 0), (..., ...), 100, -101, (slice(None), [1])):
        with pytest.raises(IndexError):
            dataset[wrong]
    with pytest.raises(IndexError):
        dataset.crops([[95, 0]], (6, 5))
    with pytest.raises(IndexError):
        dataset.crops([[-1, 0]], (6, 5))


@pytest.mark.parametrize("packing", PACKINGS)
def test_records(tmp_path, packing):
    kind = [("id", ">i8"), ("name", "S7"), ("place", "<f4", (2, 3)), ("on", "?"), ("u", "<U3"), ("in", [("x", "<i2")])]
    table = np.zeros(5000, kind)
    table["id"] = numbers(5000, "i8")
    table["name"] = [f"n{i}" for i in range(5000)]
    table["place"] = numbers((5000, 2, 3), "f4")
    table["on"] = numbers(5000, "?")
    table["u"] = [chr(0x1F600 + i % 50) for i in range(5000)]
    table["in"]["x"] = numbers(5000, "i2")
    file = torchasdf.open(write(tmp_path / "a.asdf", {"t": table}, packing))
    dataset = file["t"]
    assert dataset.dtype["place"] == "float32"
    part = dataset[10:300:7]
    assert part.keys() == set(table.dtype.names)
    for name in ("id", "place", "on"):
        same(part[name], table[10:300:7][name])
        same(dataset[name][...], table[name])
    same(dataset["place"][4:9, 1, ::2], table["place"][4:9, 1, ::2])
    same(part["in"]["x"], table["in"]["x"][10:300:7])
    same(dataset["in"]["x"][3:5], table["in"]["x"][3:5])
    assert part["name"] == [f"n{i}" for i in range(10, 300, 7)]
    assert part["u"] == table["u"][10:300:7].tolist()
    arrays = dataset.read(slice(0, 3), library="numpy")
    assert arrays["name"].tolist() == ["n0", "n1", "n2"]
    with pytest.raises(ValueError, match="no field"):
        dataset["nothing"]


def test_arrays_in_the_tree(tmp_path):
    tree = {
        "whole": numbers((3, 4), "i8"),
        "small": np.arange(6, dtype="u1").reshape(2, 3),
        "real": np.array([1.5, np.nan, np.inf, -0.0]),
        "single": np.array([0.1, 0.2], "f4"),
        "half": np.array([True, False]),
        "text": np.array(["a", "bcd"]),
        "empty": np.zeros((0, 3), "i4"),
    }
    file = torchasdf.open(write(tmp_path / "a.asdf", tree, all_array_storage="inline"))
    for name, array in tree.items():
        if name == "text":
            assert file[name][...] == ["a", "bcd"]
        else:
            same(file[name][...], array)
    same(file["whole"][1, ::2], tree["whole"][1, ::2])


def test_empty_arrays_and_single_numbers(tmp_path):
    tree = {"empty": np.zeros((0, 3), "f4"), "single": np.array(5.0), "thin": np.zeros((4, 0), "i2")}
    for packing in PACKINGS:
        file = torchasdf.open(write(tmp_path / f"{packing}.asdf", tree, packing))
        for name, array in tree.items():
            same(file[name][...], array)
        assert file["single"][()].item() == 5.0


def test_a_stream(tmp_path):
    with (tmp_path / "a.asdf").open("wb") as out:
        asdf.AsdfFile({"s": asdf.tags.core.Stream([128], np.float64)}).write_to(out)
        rows = numbers((9, 128), "f8")
        out.write(rows.tobytes())
    dataset = torchasdf.open(tmp_path / "a.asdf")["s"]
    assert dataset.shape == (9, 128)
    same(dataset[2:7, 5], rows[2:7, 5])


def test_masks(tmp_path):
    values = np.ma.array(numbers((4, 5), "f4"), mask=numbers((4, 5), "?"))
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": values, "b": np.zeros(3)}))
    same(file["a"][...], values.data)
    same(file["a"].mask[...], values.mask)
    assert file["b"].mask is None


def test_libraries_and_devices(tmp_path):
    array = numbers((4, 5), "f4")
    path = write(tmp_path / "a.asdf", {"a": array})
    assert type(torchasdf.open(path, "numpy")["a"][...]) is np.ndarray
    dataset = torchasdf.open(path)["a"]
    assert type(dataset[...]) is torch.Tensor
    assert type(dataset.read(library="numpy")) is np.ndarray
    assert type(torchasdf.open(path, None)["a"][...]) is torchasdf.Array
    assert dataset.read(device="meta").device.type == "meta"
    with pytest.raises(TypeError):
        dataset.read(library="numpy", device="meta")
    dataset[...][0, 0] = 5  # it is memory of its own


def test_jax(tmp_path):
    jax = pytest.importorskip("jax")
    array = numbers((4, 5), "f4")
    made = torchasdf.open(write(tmp_path / "a.asdf", {"a": array}), "jax")["a"][1:3]
    assert isinstance(made, jax.Array)
    same(np.asarray(made), array[1:3])


TWO_DEVICES = """
import pickle, sys
import jax, numpy as np, torchasdf

one, other = jax.devices()
file = torchasdf.open(sys.argv[1], "jax", "cpu:1")
made = file.read(["a", "b"], np.s_[1:], masked=True)
assert made["a"].values.devices() == made["b"].values.devices() == made["b"].mask.devices() == {other}
assert file["a"].read(device=one).devices() == {one}
assert pickle.loads(pickle.dumps(file["a"]))[...].devices() == {other}
half = jax.sharding.NamedSharding(jax.make_mesh((2,), ("rows",)), jax.sharding.PartitionSpec("rows"))
both = file["a"].read(device=half)
assert both.devices() == {one, other}
torchasdf.write(sys.argv[2], {"a": both, "b": made["b"].values})
"""


def test_devices_of_jax(tmp_path):
    pytest.importorskip("jax")
    array = numbers((4, 5), "f4")
    source, copy = (
        write(tmp_path / "a.asdf", {"a": array, "b": np.ma.array(array, mask=array > 5)}),
        tmp_path / "b.asdf",
    )
    flags = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu"}
    subprocess.run([sys.executable, "-c", TWO_DEVICES, source, copy], env=flags, check=True)
    same(torchasdf.open(copy)["a"][...], array)
    same(torchasdf.open(copy)["b"][...], array[1:])


def test_numbers_that_a_library_does_not_have(tmp_path):
    pytest.importorskip("jax")
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": numbers((3,), "f8")}))
    with pytest.raises(TypeError, match="float32 of float64"):
        file["a"].read(library="jax")
