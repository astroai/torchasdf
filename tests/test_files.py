"""Files that are damaged, that change, or that are elsewhere."""

import base64
import datetime
import multiprocessing
import os
import pickle
import sys
import threading
import time

import asdf
import numpy as np
import pytest

import torchasdf
from test_arrays import PACKINGS, numbers, pieces_of, same, write

HEAD = b"#ASDF 1.0.0\n#ASDF_STANDARD 1.5.0\n%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n--- !core/asdf-1.1.0\n"


def tree_of(text):
    return torchasdf.open(HEAD + text.encode() + b"\n...\n")


def test_the_tree():
    file = tree_of("""
day: 2026-12-05
moment: 2026-12-05T01:02:03.25-08:00
complex: !core/complex-1.0.0 1.5-2j
big: 123456789012345678901234567890
yes: no
shared: &s {a: [1, 2.5]}
again: *s
2: {x/y: 3, x: {y: 4}}
custom: !<tag:example.org:thing> {a: 1}
list: [{b: text}]
""")
    zone = datetime.timezone(datetime.timedelta(hours=-8))
    tree = file.tree
    assert tree["day"] == datetime.date(2026, 12, 5)
    assert tree["moment"] == datetime.datetime(2026, 12, 5, 1, 2, 3, 250000, zone)
    assert tree["complex"] == 1.5 - 2j
    assert tree["big"] == 123456789012345678901234567890
    assert tree[True] is False
    assert tree["shared"] == {"a": [1, 2.5]}
    assert tree["again"] is tree["shared"]
    assert file["2"] == {"x/y": 3, "x": {"y": 4}}
    assert file["2/x/y"] == 4
    assert file["list/0/b"] == "text"
    assert file.tag("custom") == "tag:example.org:thing"
    assert file.tag("list") is None
    assert "list/0" in file and "list/1" not in file and "list/b" not in file
    assert file.keys()[:2] == ["day", "moment"]
    with pytest.raises(KeyError):
        file["nothing"]


def test_a_path_has_the_names_that_python_gives_to_keys():
    array = "!core/ndarray-1.1.0 [1, 2]"
    keys = "14.0 14.5 -2.0 1.0e+16 1.5e+300 1.0e-5 1.25e-7 0.0001 .inf -.inf .nan 3 true no ~ 2026-01-02".split()
    keys += ["!!binary Q09O", "'false'", "'1.50'"]
    file = tree_of("\n".join(f"{key}: {{a: [{array}]}}" for key in keys))
    tree = file.tree
    assert len(tree) == len(keys)
    assert set(file.arrays()) == {f"{key}/a/0" for key in tree}
    assert file.keys() == [str(key) for key in tree]
    for key in tree:
        assert file[f"{key}/a/0"][...].tolist() == [1, 2]
        assert file.tag(f"{key}/a/0") == "tag:stsci.edu:asdf/core/ndarray-1.1.0"


def test_bytes_and_sets_in_the_tree():
    generator = np.random.default_rng(3)
    for size in [*range(9), 100, 5000]:
        wanted = generator.integers(0, 256, size, "u1").tobytes()
        text = base64.b64encode(wanted).decode()
        # What is no digit does not count, and neither does what follows the end.
        loose = "".join(letter + str(generator.choice(["", " ", "-", "_"])) for letter in text)
        for one in (f"'{text}'", "|\n  " + base64.encodebytes(wanted).decode().replace("\n", "\n  "), f"'{loose}'"):
            found = tree_of(f"a: !!binary {one}")
            assert found["a"] == wanted and type(found["a"]) is bytes
            assert found.tag("a") is None
    for damaged in ("Q", "Q0", "Q09", "Q=", "Q0=", "Q09ORQ=", "é", "Q09Oé"):
        file = tree_of(f"a: !!binary {damaged}")
        assert file["a"] == damaged
        assert file.tag("a") == file["a"].tag == "tag:yaml.org,2002:binary"
    assert tree_of("a: !!set {x, 3, 2.5, 2026-01-02}\nb: !!set\n  ? x\n  ? y\nc: !!set {}").tree == {
        "a": {"x", 3, 2.5, datetime.date(2026, 1, 2)},
        "b": {"x", "y"},
        "c": set(),
    }


def test_a_file_without_a_tree_or_blocks():
    assert torchasdf.open(b"#ASDF 1.0.0\n").tree is None
    for wrong in (b"", b"SIMPLE  =", b"#ASDF", b"text", HEAD, HEAD + b"[1\n...\n"):
        with pytest.raises((ValueError, OSError, NotImplementedError)):
            torchasdf.open(wrong)


def test_arrays_that_the_file_describes_in_a_wrong_way(tmp_path):
    block = b"\xd3BLK\x00\x30" + bytes(8) + 3 * (80).to_bytes(8, "big") + bytes(16) + bytes(range(80))

    def array(about):
        text = f"a: !core/ndarray-1.1.0 {{source: 0, datatype: float64, byteorder: little, {about}}}"
        return torchasdf.open(HEAD + text.encode() + b"\n...\n" + block)["a"]

    assert array("shape: [10]")[...].shape == (10,)
    assert array("shape: [2], offset: 64")[...].shape == (2,)
    assert array("shape: [2], offset: 72, strides: [-72]")[...].shape == (2,)
    for about in (
        *("shape: [11]", "shape: [2], offset: 65", "shape: [2], offset: -8", "shape: [2], strides: [73]"),
        *("shape: [2], strides: [-8]", "shape: [-1]", "shape: [1.5]", "shape: []\n  , strides: [8]", "shape: 10"),
        *("shape: [4611686018427387904, 4611686018427387904]", "shape: [9223372036854775807]", "shape: ['*', -1]"),
        *("shape: [3], strides: [9223372036854775807]", "shape: [100], strides: [0]", "strides: [8]"),
        *("shape: [2], offset: 9223372036854775800", "shape: [2], source: 1", "shape: [2], source: -2"),
        *("shape: [2], datatype: float80", "shape: [2], datatype: [ascii, -1]", "shape: [2], byteorder: middle"),
        *("shape: [2], source: other.asdf", "shape: [2], datatype: [ascii, 9999999999999]"),
    ):
        with pytest.raises((ValueError, OSError, NotImplementedError)):
            array(about)[...]


@pytest.mark.parametrize("packing", PACKINGS)
def test_damaged_files_raise_errors(tmp_path, monkeypatch, packing):
    pieces_of(monkeypatch, 500)
    tree = {"a": numbers((30, 40), "<f4"), "b": numbers((9,), ">i2"), "c": {"d": [1, "x"]}}
    path = write(tmp_path / "a.asdf", tree, packing, all_array_storage="internal")
    data = path.read_bytes()
    generator = np.random.default_rng(4)
    start = data.index(b"\xd3BLK")
    fine = failed = 0
    for i in range(3000):
        wrong = bytearray(data)
        match i % 4:
            case 0:
                wrong = wrong[: generator.integers(len(wrong))]
            case 1:
                wrong[start + generator.integers(54)] = generator.integers(256)
            case 2:
                wrong[generator.integers(len(wrong))] ^= 1 << generator.integers(8)
            case _:
                at = generator.integers(len(wrong))
                wrong[at : at + 8] = generator.bytes(8)
        try:
            file = torchasdf.open(bytes(wrong))
            for array in file.arrays().values():
                array[...]
                array[1:2]
            fine += 1
        except (ValueError, OSError, NotImplementedError):
            failed += 1
    assert fine and failed


def test_an_array_with_several_names(tmp_path):
    array = np.arange(5)
    file = torchasdf.open(write(tmp_path / "a.asdf", {"a": array, "b": {"c": [array, 1]}, "d": array}))
    assert sorted(file.arrays()) == ["a", "b/c/0", "d"]
    # Each of these lists has the one before it ten times.
    lists = "".join(f"l{i}: &l{i} [{', '.join([f'*l{i - 1}'] * 10)}]\n" for i in range(1, 30))
    text = f"l0: &l0 [!core/ndarray-1.1.0 [1, 2]]\n{lists}"
    assert list(tree_of(text).arrays()) == ["l0/0"]
    # With fewer of them, one can list them all.
    file = tree_of("l0: &l0 [!core/ndarray-1.1.0 [1, 2]]\nl1: &l1 [*l0, *l0]\nl2: {x: *l1}")
    assert list(file.arrays()) == ["l0/0", "l1/0/0", "l1/1/0", "l2/x/0/0", "l2/x/1/0"]


def test_a_tree_that_leads_back_to_itself(tmp_path):
    """The inverse of a transform can have the transform as its own inverse, as in files of Webb."""
    text = """
a: &a !<tag:example.org:thing>
  inverse: &b {inverse: *a, data: !core/ndarray-1.1.0 [1, 2]}
b: *b
list: &list [1, *list]
"""
    first = tree_of(text)
    torchasdf.write(tmp_path / "a.asdf", first.tree)
    for file in (first, torchasdf.open(tmp_path / "a.asdf")):
        tree = file.tree
        assert tree["a"]["inverse"]["inverse"] is tree["a"]
        assert tree["a"]["inverse"] is tree["b"]
        assert tree["list"][1] is tree["list"]
        assert file["b/inverse/inverse"].keys() == {"inverse", "data"}
        assert file.tag("b/inverse") == "tag:example.org:thing"
        assert list(file.arrays()) == ["a/inverse/data", "b/data"]
        assert file.read(["b/data"])["b/data"].tolist() == [1, 2]
        pickle.loads(pickle.dumps(file))
    with asdf.open(tmp_path / "a.asdf", ignore_unrecognized_tag=True) as other:
        assert other["a"]["inverse"]["inverse"]["inverse"]["data"].tolist() == [1, 2]


def test_ordered_maps():
    """Astropy has written the notes of its tables like that."""
    file = tree_of("m: !!omap\n- b: 1\n- a: !core/ndarray-1.1.0 [2, 3]\n- c: !!omap []\n")
    assert list(file.tree["m"]) == ["b", "a", "c"]
    assert file["m/a"][...].tolist() == [2, 3]
    assert file["m/c"] == {}


def test_checksums(tmp_path):
    path = write(tmp_path / "a.asdf", {"a": np.arange(1000), "b": np.arange(5000.0)})
    assert torchasdf.open(path).check() == []
    data = bytearray(path.read_bytes())
    data[-3000] ^= 1
    assert torchasdf.open(bytes(data)).check() == [1]
    assert repr(torchasdf.open(bytes(data))) == f"<torchasdf.File {len(data)} bytes>"


def test_an_index_that_is_wrong_is_not_used(tmp_path):
    path = write(tmp_path / "a.asdf", {str(i): np.full(100, i) for i in range(20)})
    data = path.read_bytes()
    at = data.index(b"#ASDF BLOCK INDEX")
    for wrong in (data[:at], data[: at + 60], data[:at] + data[at:].replace(b"- 2", b"- 3"), data[:at] + bytes(500)):
        file = torchasdf.open(wrong)
        assert [int(file[str(i)][99]) for i in range(20)] == list(range(20))


def test_a_file_that_changes(tmp_path):
    path = write(tmp_path / "a.asdf", {"a": np.zeros((50, 60)), "b": np.zeros(4)}, "lz4")
    file = torchasdf.open(path)
    dataset = file["a"]
    same(dataset[...], np.zeros((50, 60)))
    write(path, {"longer": "x" * 1000, "a": np.ones((50, 60))}, "zlib")
    same(dataset[3], np.ones(60))
    with pytest.raises(ValueError, match='there is no "b"'):
        file["b"][...]
    write(path, {"a": np.ones((50, 61))})
    with pytest.raises((ValueError, OSError), match="another array"):
        dataset[3]
    path.unlink()
    with pytest.raises(FileNotFoundError):
        dataset[3]


def replace(new, path):
    """Windows can refuse this at the moment when somebody opens the old file, so there a program has to try again."""
    for pause in [0.001 * 2**i for i in range(8)]:
        try:
            return os.replace(new, path)
        except PermissionError:
            time.sleep(pause)
    os.replace(new, path)


@pytest.mark.parametrize("packing", [None, "lz4"])
def test_a_file_that_is_written_again_and_again(tmp_path, packing):
    path = tmp_path / "a.asdf"
    parts = [write(tmp_path / f"{i}.asdf", {"a": np.full((400, 500), i)}, packing).read_bytes() for i in range(5)]
    path.write_bytes(parts[0])
    done = threading.Event()

    def change():
        i = 0
        while not done.is_set():
            i = (i + 1) % 5
            if i % 2:
                path.write_bytes(parts[i])
            else:
                (tmp_path / "new").write_bytes(parts[i])
                replace(tmp_path / "new", path)
            time.sleep(0.05)

    thread = threading.Thread(target=change)
    thread.start()
    try:
        dataset = torchasdf.open(path)["a"]
        seen = set()
        end = time.monotonic() + 60
        while len(seen) < 4:
            assert time.monotonic() < end
            values = dataset[50:300].unique()
            assert len(values) == 1
            seen.add(int(values[0]))
    finally:
        done.set()
        thread.join()


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not tell of a write until it ends")
def test_a_file_with_new_bytes_over_the_old_ones(tmp_path):
    path = tmp_path / "a.asdf"
    parts = [write(tmp_path / f"{i}.asdf", {"a": np.full((2000, 1000), i)}).read_bytes() for i in range(5)]
    assert len({len(part) for part in parts}) == 1
    path.write_bytes(parts[0])
    done = threading.Event()

    def change():
        # The file stays open, and nothing but the bytes changes. Windows gives it no new time then.
        with path.open("r+b", buffering=0) as file:
            i = 0
            while not done.is_set():
                i = (i + 1) % 5
                file.seek(0)
                assert file.write(parts[i]) == len(parts[i])
                time.sleep(0.05)

    thread = threading.Thread(target=change)
    thread.start()
    try:
        dataset = torchasdf.open(path)["a"]
        seen = set()
        end = time.monotonic() + 60
        reads = 0
        while len(seen) < 5 or reads < 50:
            assert time.monotonic() < end
            values = dataset[...].unique()
            assert len(values) == 1
            seen.add(int(values[0]))
            reads += 1
    finally:
        done.set()
        thread.join()


def child(dataset, answers):
    # Threads of PyTorch do not survive a fork, so NumPy adds.
    answers.put(float(dataset.read(library="numpy").sum()))


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_other_processes(tmp_path, method):
    path = write(tmp_path / "a.asdf", {"a": np.ones((2000, 3000)), "r": np.zeros(3, [("x", "f4")])}, "lz4")
    dataset = torchasdf.open(path)["a"]
    assert dataset[...].sum() == 6e6
    context = multiprocessing.get_context(method)
    answers = context.Queue()
    process = context.Process(target=child, args=(dataset, answers))
    process.start()
    assert answers.get(timeout=60) == 6e6
    process.join()
    field = pickle.loads(pickle.dumps(torchasdf.open(path, "numpy")["r"]["x"]))
    same(field[...], np.zeros(3, "f4"))
    assert type(field[...]) is np.ndarray


@pytest.mark.parametrize("packing", PACKINGS)
def test_other_places(tmp_path, packing):
    fsspec = pytest.importorskip("fsspec")
    image = np.arange(3000 * 2000, dtype="<f4").reshape(3000, 2000)
    turned = np.asfortranarray(image)
    path = write(tmp_path / "a.asdf", {"a": image, "b": turned}, packing)
    system = fsspec.filesystem("memory")
    system.pipe("/a.asdf", path.read_bytes())
    for source in ("memory://a.asdf", path.open("rb"), path.read_bytes(), str(path), fsspec.open(str(path))):
        file = torchasdf.open(source)
        same(file["a"][500:600, 7:90], image[500:600, 7:90])
        same(file["b"][500:600, 7:90:3], image[500:600, 7:90:3])
    for name in "ab":
        same(torchasdf.open("memory://a.asdf")[name][...], image)


def test_blocks_with_more_room_and_bytes_before_them():
    text = "a: !core/ndarray-1.1.0 {source: -1, datatype: uint8, shape: [3]}"
    block = b"\xd3BLK\x00\x32" + bytes(8) + b"".join(n.to_bytes(8, "big") for n in (9, 3, 3)) + bytes(18)
    data = HEAD + text.encode() + b"\n...\n" + bytes(300_000) + block + b"abcdefghi" + block + b"xyz"
    assert bytes(torchasdf.open(data)["a"][...].tolist()) == b"xyz"
    with pytest.raises((ValueError, OSError)):
        torchasdf.open(data[:-1])


def test_asdf_reads_what_we_think_it_wrote(tmp_path):
    path = write(tmp_path / "a.asdf", {"a": np.arange(5)}, "lz4")
    with asdf.open(path) as file:
        same(torchasdf.open(path)["a"][...], file["a"])


def test_plain_words_are_what_they_are_in_pyyaml():
    yaml = pytest.importorskip("yaml")
    words = """yes No on y ~ null 0 -0 +1 007 08 0o7 0x1F -0x1f 0b101 1_000 _1 0_ 190:20:30 1:60 -1:30 190:20:30.15 1. .5
        -.5 . 1e5 1.0e5 1.0e+5 1.5E-3 1.e+2 1_0.5 .inf -.inf .nan +.nan 2002-1-1 2001-12-14t21:59:43.10-05:00
        2001-12-14T21:59:43Z 99999999999999999999 -9223372036854775808 9223372036854775808 4.9e-324 0.1 1.2.3 - -a 0.
        '1' "yes" !!str\u00a01 1:_2 8:4_""".split()
    generator = np.random.default_rng(6)
    letters = list("0123456789.:-+_eExobTZ")
    words += ["".join(generator.choice(letters, generator.integers(1, 9))) for _ in range(3000)]
    for word in words:
        word = word.replace("\u00a0", " ")
        try:
            wanted = yaml.load(f"a: {word}\n", yaml.SafeLoader)["a"]
        except (ValueError, yaml.YAMLError):
            continue  # such as a day that does not exist
        found = tree_of(f"a: {word}")["a"]
        assert (type(found), str(found)) == (type(wanted), str(wanted)), word
