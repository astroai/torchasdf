"""Arrays and references that lead to other files."""

import functools
import http.server
import os
import pickle
import threading

import asdf
import numpy as np
import pytest

import torchasdf
from test_arrays import PACKINGS, numbers, same
from test_files import tree_of


@pytest.fixture
def exploded(tmp_path):
    """A file whose arrays are in files of their own, with a name that an address cannot have as it is."""
    tree = {name: numbers((40, 30), dtype) for name, dtype in (("a", "<f4"), ("b", ">i2"), ("c", "u1"))}
    folder = tmp_path / "with space"
    folder.mkdir()
    asdf.AsdfFile(tree).write_to(folder / "a bé.asdf", all_array_storage="external", all_array_compression="lz4")
    assert len(os.listdir(folder)) == 4
    return folder / "a bé.asdf", tree


def test_blocks_in_other_files(exploded, monkeypatch):
    path, tree = exploded
    file = torchasdf.open(path)
    for name, array in tree.items():
        assert file[name].compression == "lz4"
        same(file[name][3:9, 4], array[3:9, 4])
    found = file.read(list(tree), np.s_[7:20], masked=True)
    assert all(not found[name].mask.any() for name in tree)
    same(found["b"].values, tree["b"][7:20])
    # From another folder, and by a path that begins in this one.
    monkeypatch.chdir(path.parent)
    same(torchasdf.open(path.name)["a"][...], tree["a"])
    monkeypatch.chdir(path.parent.parent)
    same(torchasdf.open(f"{path.parent.name}/{path.name}")["a"][...], tree["a"])
    same(pickle.loads(pickle.dumps(file["c"]))[...], tree["c"])


def test_a_file_that_is_open_or_elsewhere(exploded):
    path, tree = exploded
    fsspec = pytest.importorskip("fsspec")
    system = fsspec.filesystem("memory")
    for other in path.parent.iterdir():
        system.pipe(f"/x/{other.name}", other.read_bytes())
    with path.open("rb") as opened:
        place = fsspec.open(f"memory://x/{path.name}")
        for source in (opened, f"memory://x/{path.name}", place):
            file = torchasdf.open(source)
            same(file["a"][3:9, 4], tree["a"][3:9, 4])
            assert file["b"].compression == "lz4"
            same(file["b"][...], tree["b"])


def test_a_server(exploded):
    pytest.importorskip("aiohttp")
    path, tree = exploded

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *given):
            pass

    handler = functools.partial(Handler, directory=path.parent.parent)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_port}/with%20space/"
        same(torchasdf.open(address + "a%20b%C3%A9.asdf")["b"][...], tree["b"])
        # A file on a disk can name one on a server.
        local = path.parent / "local.asdf"
        about = "datatype: uint8, shape: [40, 30], byteorder: little"
        text = f"a: !core/ndarray-1.1.0 {{source: '{address}a%20b%C3%A90002.asdf', {about}}}"
        text += f"\nb: {{$ref: '{address}a%20b%C3%A9.asdf#/c'}}"
        local.write_bytes(HEAD + text.encode() + b"\n...\n")
        file = torchasdf.open(local)
        same(file["a"][...], tree["c"])
        same(file.follow("b")[...], tree["c"])
        server.shutdown()


HEAD = b"#ASDF 1.0.0\n#ASDF_STANDARD 1.6.0\n%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n--- !core/asdf-1.1.0\n"


def text_with(source, about="datatype: uint8, shape: [4], byteorder: little"):
    return f"a: !core/ndarray-1.1.0 {{source: '{source}', {about}}}"


def test_nothing_on_a_server_leads_to_a_file_here(exploded):
    """Whoever writes a file on a server could otherwise have any file of this machine sent to them."""
    fsspec = pytest.importorskip("fsspec")
    path, _ = exploded
    other = path.parent / "a bé0000.asdf"
    system = fsspec.filesystem("memory")
    assert other.exists()
    for name in (
        other.as_uri(),
        str(other),
        f"file:{other}",
        f"local://{other}",
        f"memory://{other}",
        f"file::{other}",
    ):
        text = HEAD + text_with(name).encode() + b"\n...\n"
        system.pipe("/y/a.asdf", text)
        for source in ("memory://y/a.asdf", text):
            with pytest.raises((OSError, NotImplementedError)):
                torchasdf.open(source)["a"][...]
            reference = HEAD + f"a: {{$ref: '{name}#/a'}}\n...\n".encode()
            with pytest.raises((OSError, NotImplementedError)):
                torchasdf.open(reference).follow("a")


def test_what_is_wrong_with_other_files(tmp_path):
    def open_with(source, **how):
        (tmp_path / "a.asdf").write_bytes(HEAD + text_with(source, **how).encode() + b"\n...\n")
        return torchasdf.open(tmp_path / "a.asdf")["a"]

    asdf.AsdfFile({"b": np.arange(4, dtype="u1")}).write_to(tmp_path / "b.asdf")
    assert open_with("b.asdf")[...].tolist() == [0, 1, 2, 3]
    assert open_with((tmp_path / "b.asdf").as_uri())[...].tolist() == [0, 1, 2, 3]
    with pytest.raises(FileNotFoundError):
        open_with("c.asdf")[...]
    # A block has all elements of the array, and somebody has to have a block.
    for about in ("datatype: uint8, shape: [5], byteorder: little", "datatype: uint8, shape: ['*'], byteorder: little"):
        with pytest.raises((ValueError, OSError, NotImplementedError)):
            open_with("b.asdf", about=about)[...]
    (tmp_path / "c.asdf").write_bytes(HEAD + b"a: 1\n...\n")
    (tmp_path / "d.asdf").write_bytes(b"text")
    for name in ("c.asdf", "d.asdf", "s3://bucket/key", "%ff.asdf"):
        with pytest.raises((ValueError, OSError, NotImplementedError)):
            open_with(name)[...]
    # Nothing is opened before somebody reads it.
    assert open_with("missing.asdf").shape == (4,)


def test_another_program_changes_the_other_file(tmp_path):
    path, other = tmp_path / "a.asdf", tmp_path / "b.asdf"
    path.write_bytes(HEAD + text_with("b.asdf").encode() + b"\n...\n")
    for i in range(5):
        asdf.AsdfFile({"b": np.full(4, i, dtype="u1")}).write_to(other)
        if i == 0:
            file = torchasdf.open(path)
        assert file["a"][...].tolist() == [i] * 4


@pytest.mark.parametrize("packing", PACKINGS)
def test_every_compression(tmp_path, packing):
    array = numbers((50, 30), "<f4")
    path = tmp_path / "a.asdf"
    asdf.AsdfFile({"a": array}).write_to(path, all_array_storage="external", all_array_compression=packing)
    file = torchasdf.open(path)
    assert file["a"].compression == packing
    same(file["a"][4:7, ::2], array[4:7, ::2])


def test_references(tmp_path):
    array = numbers((5, 3), "<f4")
    path, other = tmp_path / "a.asdf", tmp_path / "b.asdf"
    asdf.AsdfFile({"x": {"y/z": [1, {"~": array}]}, "n": 5}).write_to(other)
    text = "a: {$ref: 'b.asdf#/x/y~1z/1/~0'}\nb: {$ref: '#/c/0'}\nc: [7]\nd: {$ref: b.asdf}\ne: {$ref: 'b.asdf#/m'}"
    path.write_bytes(HEAD + text.encode() + b"\n...\n")
    file = torchasdf.open(path, library="numpy")
    same(file.follow("a")[...], array)
    assert type(file.follow("a")[...]) is np.ndarray
    assert file.follow("b") == 7
    assert file.follow("d")["n"] == 5
    with pytest.raises(KeyError):
        file.follow("e")
    with pytest.raises(ValueError):
        file.follow("c")


def test_numbers_of_any_length():
    big = 12345678901234567890123
    words = [big & 0xFFFFFFFF, big >> 32 & 0xFFFFFFFF, big >> 64]
    text = "a: !core/integer-1.1.0 {{sign: '{sign}', string: '{string}', words: !core/ndarray-1.1.0 {words}}}"
    assert tree_of(text.format(sign="-", string=-big, words=words))["a"] == -big
    assert tree_of(text.format(sign="+", string="what", words=words))["a"]["sign"] == "+"


def test_tags_stay_with_what_they_are_about():
    file = tree_of("a: !unit/unit-1.0.0 m\nb: !<tag:x.org:l> [1, !<asdf://y.org/m> {c: !core/constant-1.0.0 5}]")
    for tree in (file.tree, pickle.loads(pickle.dumps(file.tree))):
        assert (tree["a"], tree["a"].tag) == ("m", "tag:stsci.edu:asdf/unit/unit-1.0.0")
        assert (tree["b"], tree["b"].tag) == ([1, {"c": 5}], "tag:x.org:l")
        assert tree["b"][1].tag == "asdf://y.org/m"
        assert tree.tag == "tag:stsci.edu:asdf/core/asdf-1.1.0"
        assert repr(tree["b"]) == "[1, {'c': 5}]"
        assert isinstance(tree["a"], torchasdf.TaggedStr)
