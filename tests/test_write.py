"""What `write` makes, read by the library asdf."""

import array
import datetime
import enum
import hashlib
import io
import pickle
import warnings
from collections import OrderedDict, namedtuple

import asdf
import numpy as np
import pytest
import torch
import yaml

import torchasdf
from test_arrays import PACKINGS, TYPES, numbers, same, write
from test_files import HEAD

LEVELS = {"zlib": 1, "bzp2": 1, "zstd": 7}


def read(path, **how):
    """All of a file, as the library asdf has it. It says something about anything that is not as it should be."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with asdf.open(path, lazy_load=False, memmap=False, validate_checksums=True, **how) as file:
            return {key: value for key, value in file.tree.items() if key not in ("asdf_library", "history")}


def text_of(path):
    """The tree as it is in the file."""
    return path.read_bytes().partition(b"\n...\n")[0].decode()


def blocks(path):
    """The head and the bytes of all blocks, without a look at the index."""
    data, found = path.read_bytes(), []
    at = data.index(b"\xd3BLK")
    while data[at : at + 4] == b"\xd3BLK":
        used, size = (int.from_bytes(data[at + i : at + i + 8]) for i in (22, 30))
        found.append((data[at + 10 : at + 14], size, data[at + 38 : at + 54], data[at + 54 : at + 54 + used]))
        at += 54 + int.from_bytes(data[at + 14 : at + 22])
    return found


@pytest.mark.parametrize("packing", PACKINGS)
@pytest.mark.parametrize("shape", [(), (0,), (3, 0, 2), (7, 11), (40, 1000)])
def test_every_type(tmp_path, packing, shape):
    tree = {name: np.asarray(numbers(shape, name)) for name in TYPES}
    torchasdf.write(tmp_path / "a.asdf", tree, compression=packing)
    found, file = read(tmp_path / "a.asdf"), torchasdf.open(tmp_path / "a.asdf")
    for name, made in tree.items():
        equal(found[name], made)
        same(file[name][...], made)
        assert file[name].compression == (packing if made.size else None)
    assert file.check() == []
    assert index(tmp_path / "a.asdf") == len(TYPES)


def index(path):
    """How many blocks the index at the end has. All of them are there."""
    data = path.read_bytes()
    places = yaml.safe_load(data.rpartition(b"#ASDF BLOCK INDEX\n")[2])
    assert all(data[at : at + 4] == b"\xd3BLK" for at in places)
    return len(places)


def equal(found, made):
    """Compare an array of the library asdf, which keeps the order of bytes, with what was written."""
    made = np.asarray(made)
    assert found.dtype == made.dtype
    same(found.astype(found.dtype.newbyteorder("=")), made)


@pytest.mark.parametrize("packing", PACKINGS)
def test_long_blocks_between_short_ones(tmp_path, packing):
    # The pieces of LZ4 have 4 MB, and there are several of them in each thread.
    sizes = [5, 16_384, 16_385, 1_048_576, 1_048_577, 7, 3_500_000, 9, 9, 100_000]
    tree = {f"a{i}": np.arange(size, dtype="<f4") for i, size in enumerate(sizes)}
    tree["a6"] = numbers(sizes[6], "<f4")
    torchasdf.write(tmp_path / "a.asdf", tree, compression=packing)
    found, file = read(tmp_path / "a.asdf"), torchasdf.open(tmp_path / "a.asdf")
    for name, made in tree.items():
        equal(found[name], made)
        same(file[name][3:], made[3:])
    for _, size, checksum, data in blocks(tmp_path / "a.asdf"):
        assert checksum == hashlib.md5(data).digest()
        assert packing or size == len(data)


@pytest.mark.parametrize("packing", LEVELS)
def test_levels(tmp_path, packing):
    if packing not in PACKINGS:
        pytest.skip("the library asdf cannot read it without asdf-compression")
    made = np.arange(100_000) ** 2 % 1001
    sizes = []
    for level in (None, LEVELS[packing]):
        torchasdf.write(tmp_path / "a.asdf", {"a": made}, compression=packing, level=level, overwrite=True)
        equal(read(tmp_path / "a.asdf")["a"], made)
        sizes.append(sum(len(data) for *_, data in blocks(tmp_path / "a.asdf")))
    assert sizes[0] != sizes[1]
    with pytest.raises(ValueError, match="level"):
        torchasdf.write(tmp_path / "b.asdf", {"a": made}, compression=packing, level=1000)
    with pytest.raises(ValueError, match="has no levels"):
        torchasdf.write(tmp_path / "b.asdf", {"a": made}, compression="lz4", level=1)
    assert not (tmp_path / "b.asdf").exists()


def test_all_that_a_tree_can_have(tmp_path):
    class Colour(enum.IntEnum):
        RED = 3

    Pair = namedtuple("Pair", "one other")
    words = [
        "",
        "yes",
        "1",
        "1.5",
        "~",
        "null",
        "a: b",
        "#",
        "- a",
        " a ",
        "a\nb\n",
        "é😀",
        "2020-01-01",
        "\t\x00\x85",
        "<<",
    ]
    tree = {
        "words": words,
        "numbers": [0, -1, 2**63 - 1, -(2**63), 1.0, -0.0, 1e300, 5e-324, 0.1, float("inf"), -float("inf")],
        "others": [None, True, False, 1 - 2.5j, complex("inf")],
        "day": datetime.date(2026, 1, 2),
        "moment": datetime.datetime(2026, 1, 2, 3, 4, 5, 678),
        "empty": [{}, []],
        "deep": {"a": {"b": [[1, [2, {"c": "d"}]], 3]}},
        "tuple": (1, "a"),
        "ordered": OrderedDict([("z", 1), ("a", 2)]),
        "long": ["a long text of several words"] * 20,
        "bytes": [b"", b"a", b"ab", b"abc", bytes(range(256)) * 9, np.bytes_(b"abcd")],
        "sets": [set(), {"b", "a", 3, True}],
    }
    torchasdf.write(tmp_path / "a.asdf", tree)
    found = read(tmp_path / "a.asdf")
    assert list(found["ordered"]) == ["z", "a"]
    assert repr(found["numbers"]) == repr(tree["numbers"])
    assert found == {**tree, "tuple": [1, "a"]}
    here = torchasdf.open(tmp_path / "a.asdf").tree
    assert {key: here[key] for key in tree} == found

    # Keys that are no texts, and classes that stand on those of Python.
    more = {
        1: "a",
        "1": 3,
        "pair": Pair(1, 2),
        "colour": Colour.RED,
        "numpy": [np.float32(0.5), np.int8(3), np.True_],
    }
    torchasdf.write(tmp_path / "b.asdf", more)
    found = read(tmp_path / "b.asdf")
    assert found == {1: "a", "1": 3, "pair": [1, 2], "colour": 3, "numpy": [0.5, 3, True]}


def test_keys_of_every_type(tmp_path):
    """Version 1.6.0 of the standard has only texts, whole numbers and bools for them. Files of others have more."""
    moment = datetime.datetime(2026, 1, 2, 3, 4, 5, 678)
    keys = [14.0, 1.5, 1e16, 1e-5, float("inf"), None, b"ab", b"", datetime.date(2026, 1, 2), moment, np.float64(2.5)]
    keys += [3, True, "14.5", "x" * 600]
    tree = {"a": {key: {"b": [i, key]} for i, key in enumerate(keys)}, "array": np.arange(4), "long": 2**80}
    torchasdf.write(tmp_path / "a.asdf", tree)
    assert "#ASDF_STANDARD 1.5.0\n" in text_of(tmp_path / "a.asdf")
    file = torchasdf.open(tmp_path / "a.asdf")
    torchasdf.write(tmp_path / "b.asdf", file.tree)
    for name in "ab":
        found = read(tmp_path / f"{name}.asdf")
        assert found["a"] == tree["a"] == file["a"]
        assert [type(key) for key in found["a"]] == [type(key) for key in file["a"]]
        assert found["array"].tolist() == [0, 1, 2, 3] and found["long"] == 2**80
    # A set can have all of them in any version.
    torchasdf.write(tmp_path / "c.asdf", {"a": set(keys)})
    assert "#ASDF_STANDARD 1.6.0\n" in text_of(tmp_path / "c.asdf")
    assert read(tmp_path / "c.asdf")["a"] == set(keys) == torchasdf.open(tmp_path / "c.asdf")["a"]


def test_numbers_of_any_length(tmp_path):
    many = [2**63, 2**64 - 1, -(2**63) - 1, 2**200 + 3, -(2**100)]
    torchasdf.write(tmp_path / "a.asdf", {"a": many})
    assert [int(number) for number in read(tmp_path / "a.asdf")["a"]] == many
    assert torchasdf.open(tmp_path / "a.asdf")["a"] == many


def test_whatever_has_numbers(tmp_path):
    jax = pytest.importorskip("jax")
    whole = numbers((6, 8), "<f4")
    tree = {
        "torch": torch.from_numpy(whole),
        "turned": torch.from_numpy(whole).T,
        "steps": torch.from_numpy(whole)[1::2, ::3],
        "learned": torch.nn.Parameter(torch.from_numpy(whole)),
        "conjugate": torch.from_numpy(numbers((2, 3), "<c8")).conj(),
        "jax": jax.numpy.asarray(whole),
        "fortran": np.asfortranarray(whole),
        "backwards": whole[::-1, ::-2],
        "read-only": np.broadcast_to(whole[0], (3, 8)),
        "buffer": array.array("d", [1, 2, 3]),
        "view": memoryview(whole),
        "number": torch.tensor(1.5),
        "matrix": np.matrix([[1, 2]]),
        "ours": torchasdf.open(write(tmp_path / "b.asdf", {"a": whole}), library=None)["a"][1:3],
    }
    plain = {key: value.detach().resolve_conj() if torch.is_tensor(value) else value for key, value in tree.items()}
    wanted = {key: np.asarray(value) for key, value in plain.items() if key != "ours"}
    torchasdf.write(tmp_path / "a.asdf", tree)
    found = read(tmp_path / "a.asdf")
    for name, made in wanted.items():
        equal(found[name], np.ascontiguousarray(made).reshape(made.shape))
    equal(found["ours"], whole[1:3])


def test_texts_and_records(tmp_path):
    inner = np.dtype([("x", ">f8", (2,)), ("y", "S3")])
    records = np.zeros((2, 3), dtype=np.dtype([("a", "<i2"), ("b", inner), ("c", "<U4"), ("d", "?")], align=True))
    records["a"], records["b"]["x"] = numbers((2, 3), "<i2"), numbers((2, 3, 2), ">f8")
    records["b"]["y"], records["c"], records["d"][0] = b"ab", "é😀", True
    tree = {
        "ascii": np.array([[b"a", b"bcd"]]),
        "ucs4": np.array(["é", "😀bc"], dtype=">U4"),
        "records": records,
        "part": records[::-1, 1:],
        "empty": np.zeros(3, "S0"),
    }
    torchasdf.write(tmp_path / "a.asdf", tree)
    found, file = read(tmp_path / "a.asdf"), torchasdf.open(tmp_path / "a.asdf", library="numpy")
    for name in ("ascii", "ucs4", "records", "part"):
        assert (found[name] == tree[name]).all(), name
        assert found[name].dtype.names == tree[name].dtype.names
    same(file["records"]["b"]["x"][1], records["b"]["x"][1])
    assert file["records"]["c"][0, 0] == "é😀"
    with pytest.raises(ValueError, match="ASCII"):
        torchasdf.write(tmp_path / "b.asdf", {"a": np.array([b"\xff"])})


def test_masks(tmp_path):
    values, mask = numbers((5, 6), "<f4"), numbers((5, 6), "?")
    records = np.ma.array(np.zeros(3, dtype=[("a", "<f4"), ("b", "<i4")]), mask=[(1, 0), (0, 0), (0, 1)])
    tree = {
        "numpy": np.ma.array(values, mask=mask),
        "none": np.ma.array(values),
        "torch": torchasdf.Masked(torch.from_numpy(values), torch.from_numpy(mask)),
        "number": torchasdf.Masked(torch.tensor([1.0, -99.0]), -99.0),
    }
    torchasdf.write(tmp_path / "a.asdf", tree)
    found, file = read(tmp_path / "a.asdf"), torchasdf.open(tmp_path / "a.asdf")
    for name in ("numpy", "torch"):
        equal(found[name].mask, mask)
        equal(found[name].data, values)
    assert file["none"].mask is None
    assert found["number"].mask.tolist() == [False, True]
    with pytest.raises(ValueError, match=r"Expand it to \[5, 6\]"):
        torchasdf.write(tmp_path / "b.asdf", {"a": torchasdf.Masked(torch.from_numpy(values), mask[0])})

    torchasdf.write(tmp_path / "b.asdf", {"a": records})
    file = torchasdf.open(tmp_path / "b.asdf")
    assert file["a"].read(masked=True)["b"].mask.tolist() == [False, False, True]
    # Copies have the same masks, also of fields and of parts.
    for source in (torchasdf.open(tmp_path / "a.asdf"), file):
        torchasdf.write(tmp_path / "c.asdf", source.tree, overwrite=True)
        again = torchasdf.open(tmp_path / "c.asdf")
        for name in source.arrays():
            if not name.endswith("mask"):
                assert str(again[name].read(masked=True)) == str(source[name].read(masked=True))
    torchasdf.write(tmp_path / "d.asdf", {"b": file["a"]["b"], "again": torchasdf.Masked(file["a"]["b"], 7)})
    found = read(tmp_path / "d.asdf")
    assert found["b"].mask.tolist() == [False, False, True]
    assert torchasdf.open(tmp_path / "d.asdf")["again"].mask == 7


def test_where_arrays_go(tmp_path):
    tree = {"a": {"one": np.arange(3.0), "two": np.arange(4) * 2**40}, "b": np.arange(5, dtype=">u2"), "c": np.zeros(9)}
    path = tmp_path / "a é.asdf"
    torchasdf.write(path, tree, inline=["a"], external=["b"], compression={"": None, "c": "zlib"})
    text = text_of(path)
    assert "[0.0, 1.0, 2.0]" in text and "a%20%C3%A90000.asdf" in text
    assert sorted(place.name for place in tmp_path.iterdir()) == ["a é.asdf", "a é0000.asdf"]
    assert [label for label, *_ in blocks(path)] == [b"zlib"]
    found, file = read(path), torchasdf.open(path)
    for one, other in (
        (found["a"]["one"], tree["a"]["one"]),
        (found["a"]["two"], tree["a"]["two"]),
        (found["b"], tree["b"]),
    ):
        equal(one, other)
    same(file["b"][1:], tree["b"][1:])
    same(file["a/two"][...], tree["a"]["two"])

    # A copy has them in itself, or in files of its own.
    torchasdf.write(tmp_path / "b.asdf", file.tree)
    assert "one: !core/ndarray-1.1.0\n    data" in text_of(tmp_path / "b.asdf")
    path.rename(tmp_path / "c.asdf")
    equal(read(tmp_path / "b.asdf")["b"], tree["b"])
    torchasdf.write(tmp_path / "d.asdf", torchasdf.open(tmp_path / "b.asdf").tree, external=True, compression="lz4")
    assert not tmp_path.joinpath("d0004.asdf").exists()
    file = torchasdf.open(tmp_path / "d.asdf")
    assert [file[name].compression for name in ("a/one", "b", "c")] == ["lz4"] * 3
    equal(read(tmp_path / "d.asdf")["a"]["two"], tree["a"]["two"])

    for wrong in ({"inline": ["a/three"]}, {"external": ["d"]}, {"compression": {"a/one/x": "lz4"}}, {"stream": "d"}):
        with pytest.raises(ValueError, match="there is no array at"):
            torchasdf.write(tmp_path / "e.asdf", tree, **wrong)
    assert not (tmp_path / "e.asdf").exists()


@pytest.mark.parametrize("dtype", [*TYPES, "U3", "S3"])
def test_inline_arrays_of_every_type(tmp_path, dtype):
    made = numbers((3, 2), dtype) if dtype in TYPES else np.array([["a", "bcd"], ["", "yes"]], dtype)
    if made.dtype.kind in "fc":
        # These are no numbers in YAML.
        made[0, 0], made[0, 1], made[1, 0] = np.nan, np.inf, -0.0
    records = np.zeros(2, dtype=[("a", dtype, (3, 2) if dtype in TYPES else (2, 2)), ("b", "<i4")])
    records["a"] = made
    torchasdf.write(tmp_path / "a.asdf", {"a": made, "b": records}, inline=True)
    found, file = read(tmp_path / "a.asdf"), torchasdf.open(tmp_path / "a.asdf", library="numpy")
    assert not file["a"].compression and b"\xd3BLK" not in (tmp_path / "a.asdf").read_bytes()
    for one, wanted in ((found["a"], made), (found["b"]["a"], records["a"]), (found["b"]["b"], records["b"])):
        np.testing.assert_array_equal(np.asarray(one), wanted)
    np.testing.assert_array_equal(np.array(file["a"][...]), made.astype("U3") if dtype == "S3" else made)
    np.testing.assert_array_equal(np.array(file["b"]["a"][1]), made.astype("U3") if dtype == "S3" else made)


@pytest.mark.parametrize("packing", PACKINGS)
def test_copies_have_the_same_blocks(tmp_path, packing):
    whole = np.arange(300_000, dtype=">i4").reshape(500, 600)
    tree = {
        "small": np.arange(9),
        "whole": whole,
        "part": whole[3:9],
        "other": numbers(70_000, "<f4"),
        "name": "a",
    }
    with asdf.config_context() as config:
        config.default_array_save_base = True
        before = write(tmp_path / "a.asdf", tree, packing)
    file = torchasdf.open(before)
    torchasdf.write(tmp_path / "b.asdf", {**file.tree, "name": "b", "new": torch.arange(5)})
    found = read(tmp_path / "b.asdf")
    assert found["name"] == "b" and found["new"].tolist() == [0, 1, 2, 3, 4]
    for name in ("small", "whole", "part", "other"):
        equal(found[name], tree[name])
    # The part is still one of the other, and nobody has unpacked anything.
    old, new = blocks(before), blocks(tmp_path / "b.asdf")
    assert len(old) == 3 and len(new) == 4
    assert set(old) < set(new)

    for other in {None, "lz4", "zlib"} - {packing}:
        torchasdf.write(tmp_path / "c.asdf", file.tree, compression=other, overwrite=True)
        file_again = torchasdf.open(tmp_path / "c.asdf")
        assert file_again["whole"].compression == other and file_again.check() == []
        equal(read(tmp_path / "c.asdf")["part"], tree["part"])
    # The same codec is no reason to do it again.
    torchasdf.write(tmp_path / "d.asdf", file.tree, compression=packing)
    assert sorted(blocks(tmp_path / "d.asdf")) == sorted(old)

    # A copy can take the place of the file that it comes from.
    torchasdf.write(before, {"only": file["part"], "inline": file["small"]}, overwrite=True, inline=["inline"])
    found = read(before)
    equal(found["only"], tree["part"])
    equal(found["inline"], tree["small"])


def test_names_that_look_the_same(tmp_path):
    """Two arrays can have the same path, but each has its own numbers."""
    tree = {
        "a": {"b/c": torch.arange(3), "b": {"c": torch.arange(4)}},
        "x": {"": torch.arange(5), "1": torch.arange(6)},
    }
    torchasdf.write(tmp_path / "a.asdf", tree)
    file = torchasdf.open(tmp_path / "a.asdf")
    found = pickle.loads(pickle.dumps(file)).tree
    assert found["a"]["b/c"].path == found["a"]["b"]["c"].path == "a/b/c"
    for one, other in ((found["a"]["b/c"], 3), (found["a"]["b"]["c"], 4), (found["x"][""], 5), (found["x"]["1"], 6)):
        assert len(pickle.loads(pickle.dumps(one))[...]) == len(one) == other
    assert file["x/"].shape == (5,)
    assert file["a/b/"].keys() == {"c"}


def test_shared_things_stay_shared(tmp_path):
    numbers_ = torch.arange(100.0)
    both = {"a": numbers_, "b": "text"}
    torchasdf.write(tmp_path / "a.asdf", {"one": both, "other": both, "again": numbers_})
    assert len(blocks(tmp_path / "a.asdf")) == 1
    with asdf.open(tmp_path / "a.asdf") as file:
        assert file["one"] is file["other"]
        assert file["again"] is file["one"]["a"]
    deep = []
    for _ in range(1000):
        deep = [deep]
    with pytest.raises(ValueError, match="deep"):
        torchasdf.write(tmp_path / "b.asdf", {"a": deep})


def test_tags_and_history_stay(tmp_path):
    text = "#ASDF 1.0.0\n#ASDF_STANDARD 1.6.0\n%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n%TAG !r! asdf://other.org/tags/\n---\n"
    text += "a: !r!thing-1.0.0 {b: !r!list-1.0.0 [1], c: !r!text-1.0.0 yes, d: !<tag:x,y%20z> {}}\n"
    text += "history: {entries: [!core/history_entry-1.0.0 {description: made, time: 2020-01-01T00:00:00}]}\n...\n"
    (tmp_path / "a.asdf").write_text(text)
    file = torchasdf.open(tmp_path / "a.asdf")
    tree = file.tree
    tree["a"]["b"].append(2)
    tree["new"] = torchasdf.TaggedDict({"x": 1}, "asdf://other.org/tags/new-1.0.0")
    torchasdf.write(tmp_path / "b.asdf", tree)
    again = torchasdf.open(tmp_path / "b.asdf")
    for path in ("a", "a/b", "a/c", "a/d", "history/entries/0"):
        assert again.tag(path) == file.tag(path) is not None
    assert again.tag("new") == "asdf://other.org/tags/new-1.0.0"
    assert again["a/b"] == [1, 2]
    assert again["history"] == file["history"]
    assert again["asdf_library"]["name"] == "torchasdf"


def test_rows_that_come_later(tmp_path):
    path = tmp_path / "a.asdf"
    row = np.arange(6, dtype="<f4").reshape(2, 3)
    torchasdf.write(path, {"rows": np.zeros((0, 2, 3), "<f4"), "other": np.arange(4)}, stream="rows")
    assert torchasdf.open(path)["rows"].shape == (0, 2, 3)
    file = torchasdf.open(path)
    for i in range(1, 4):
        assert torchasdf.append(path, torch.from_numpy(row[None]) * i) == i
        same(torchasdf.open(path)["rows"][i - 1], row * i)
        equal(read(path)["rows"], np.stack([row * j for j in range(1, i + 1)]))
    # A number of rows, in the other order of bytes, by the name of the array.
    assert torchasdf.append(path, np.stack([row] * 1000).astype(">f4"), "rows") == 1003
    equal(read(path)["rows"][-1], row)
    equal(read(path)["other"], np.arange(4))
    with pytest.raises(OSError, match="is another array since the file was opened"):
        file["rows"][...]

    size = path.stat().st_size
    for wrong in (row, row[None].astype("<f8"), row[None, :, :2], np.ma.array(row[None], mask=True)):
        with pytest.raises((ValueError, TypeError)):
            torchasdf.append(path, wrong)
    with pytest.raises(ValueError, match="'?other"):
        torchasdf.append(path, np.arange(4), "other")
    assert path.stat().st_size == size
    # Somebody has stopped in the middle of a row.
    with path.open("ab") as file:
        file.write(b"abc")
    assert torchasdf.append(path, row[None] + 1) == 1004
    equal(read(path)["rows"][-1], row + 1)

    # A copy has an end, if nobody wants another stream.
    torchasdf.write(tmp_path / "b.asdf", torchasdf.open(path).tree)
    equal(read(tmp_path / "b.asdf")["rows"][-1], row + 1)
    with pytest.raises(ValueError, match="has an end"):
        torchasdf.append(tmp_path / "b.asdf", row[None])
    torchasdf.write(tmp_path / "c.asdf", torchasdf.open(path).tree, stream="rows")
    assert torchasdf.append(tmp_path / "c.asdf", row[None]) == 1005
    # A stream of the library asdf is no other.
    stream = asdf.tags.core.StreamType if hasattr(asdf.tags.core, "StreamType") else asdf.tags.core.Stream
    asdf.AsdfFile({"a": stream([3], np.int64)}).write_to(tmp_path / "d.asdf")
    assert torchasdf.append(tmp_path / "d.asdf", torch.ones(2, 3, dtype=torch.int64)) == 2
    assert read(tmp_path / "d.asdf")["a"].tolist() == [[1] * 3] * 2


def test_targets(tmp_path):
    fsspec = pytest.importorskip("fsspec")
    tree = {"a": np.arange(100_000), "b": np.arange(3)}
    wanted = tmp_path / "a.asdf"
    torchasdf.write(str(wanted), tree)
    memory = io.BytesIO()
    torchasdf.write(memory, tree)
    assert memory.getvalue() == wanted.read_bytes()
    with (tmp_path / "b.asdf").open("wb") as file:
        torchasdf.write(file, tree)
    assert (tmp_path / "b.asdf").read_bytes() == wanted.read_bytes()

    torchasdf.write("memory://there/a.asdf", tree, external=["b"])
    assert fsspec.filesystem("memory").exists("/there/a0000.asdf")
    file = torchasdf.open("memory://there/a.asdf")
    same(file["b"][...], tree["b"])
    same(file["a"][5:], tree["a"][5:])
    for target in (wanted, "memory://there/a.asdf"):
        with pytest.raises(FileExistsError):
            torchasdf.write(target, tree)
        torchasdf.write(target, {"c": 1}, overwrite=True)
        assert torchasdf.open(target)["c"] == 1
    with pytest.raises(ValueError, match="external"):
        torchasdf.write(io.BytesIO(), tree, external=True)
    with pytest.raises(FileNotFoundError, match="nowhere"):
        torchasdf.write(tmp_path / "nowhere" / "a.asdf", tree)
    with pytest.raises(TypeError):
        torchasdf.write(3, tree)
    with pytest.raises(TypeError, match="dict"):
        torchasdf.write(tmp_path / "c.asdf", [1])
    assert sorted(place.name for place in tmp_path.iterdir()) == ["a.asdf", "b.asdf"]


@pytest.mark.parametrize(
    "value, error, what",
    [
        (bytearray(b"ab"), TypeError, "frombuffer"),
        ({(1, 2)}, TypeError, "key"),
        ({2**70: 1}, TypeError, "key"),
        (torch.ones(2, dtype=torch.bfloat16), TypeError, "bfloat16"),
        (torch.eye(3).to_sparse(), TypeError, "to_dense"),
        (np.array(["2020-01-01"], "M8[D]"), TypeError, "astropy"),
        (np.array([object()]), TypeError, "object"),
        (object(), TypeError, "object"),
        ({(1, 2): 3}, TypeError, "key"),
        ({1j: 3}, TypeError, "key"),
    ],
)
def test_what_has_no_place_in_a_file(tmp_path, value, error, what):
    with pytest.raises(error, match=what):
        torchasdf.write(tmp_path / "a.asdf", {"a": value})
    assert list(tmp_path.iterdir()) == []


def test_long_doubles(tmp_path):
    """They are longer than a float64 on some machines, and the same on Macs with ARM and on Windows."""
    value = np.ones(3, np.longdouble)
    if value.itemsize == 8:
        torchasdf.write(tmp_path / "a.asdf", {"a": value})
        same(torchasdf.open(tmp_path / "a.asdf")["a"][...], value.astype("f8"))
    else:
        with pytest.raises(TypeError, match="longdouble|float128|float96"):
            torchasdf.write(tmp_path / "a.asdf", {"a": value})


def test_a_file_that_changes_meanwhile(tmp_path):
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": np.arange(9)}))
    write(tmp_path / "a.asdf", {"a": np.arange(8), "b": np.arange(9)})
    with pytest.raises(OSError, match="changed since it was opened"):
        torchasdf.write(tmp_path / "b.asdf", file.tree)
    assert not (tmp_path / "b.asdf").exists()


def test_an_array_that_nobody_can_read(tmp_path):
    (tmp_path / "a.asdf").write_bytes(
        HEAD + b"a: !core/ndarray-1.1.0 {source: 0, datatype: float128, shape: [1]}\n...\n"
    )
    tree = torchasdf.open(tmp_path / "a.asdf").tree
    with pytest.raises(NotImplementedError, match="cannot read the array"):
        torchasdf.write(tmp_path / "b.asdf", tree)
