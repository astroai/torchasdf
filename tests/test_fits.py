"""ASDF files within FITS files, as Webb has them. stdatamodels writes them, and says what is right."""

import pickle

import asdf
import numpy as np
import pytest

import torchasdf
from test_arrays import numbers, same

fits = pytest.importorskip("astropy.io.fits")
asdf_in_fits = pytest.importorskip("stdatamodels.asdf_in_fits")

IMAGES = ["u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"]
# Astropy takes i1 for a column of yes and no.
COLUMNS = [*(kind for kind in IMAGES if kind != "i1"), "?", "c8", "c16", "S1", "S7"]


def save(path, hdus, tree):
    """The arrays in `tree` that are the data of an HDU are only there."""
    asdf_in_fits.write(path, tree, fits.HDUList([fits.PrimaryHDU(), *hdus]), overwrite=True)
    return path


def image(name, array, version=1):
    return fits.ImageHDU(array, name=name, ver=version)


def same_table(mine, table):
    assert list(mine) == list(table.dtype.names)
    for name, column in mine.items():
        column = np.array(column) if isinstance(column, list) else column
        if column.dtype.kind == "U":
            assert column.tolist() == table[name].astype(str).tolist()
        else:
            same(column, table[name])


@pytest.fixture
def cube(tmp_path):
    """A file like a calibrated image, and what is in it."""
    data = numbers((5, 30, 40), "f4")
    flags = numbers((5, 30, 40), "u4", 1)
    small = np.arange(6.0).reshape(2, 3)
    hdus = [image("SCI", data), image("DQ", flags), image("SCI", data[0] * 2, 2)]
    tree = {"data": hdus[0].data, "dq": hdus[1].data, "slits": [{"data": hdus[2].data}], "meta": {"small": small}}
    path = save(tmp_path / "cube.fits", hdus, tree)
    return path, {"data": data, "dq": flags, "slits/0/data": data[0] * 2, "meta/small": small}


def test_images_and_what_is_beside_them(cube):
    path, wanted = cube
    file = torchasdf.open(path)
    assert set(file.arrays()) == set(wanted)
    starts = [[0, 0, 0], [4, 20, 25], [2, 7, 3]]
    for name, array in wanted.items():
        dataset = file[name]
        assert (dataset.shape, dataset.dtype, dataset.compression) == (array.shape, array.dtype.name, None)
        same(dataset[...], array)
        same(dataset[..., 1:, ::2], array[..., 1:, ::2])
        same(dataset[1, [1, 0, 1]], array[1, [1, 0, 1]])
    crops = file.crops(["data", "dq"], starts, (1, 10, 15))
    for name in ("data", "dq"):
        same(crops[name], np.stack([wanted[name][a : a + 1, b : b + 10, c : c + 15] for a, b, c in starts]))
    assert file.check() == []
    same(pickle.loads(pickle.dumps(file["dq"]))[...], wanted["dq"])
    same(torchasdf.open(path.read_bytes())["dq"][3], wanted["dq"][3])
    with open(path, "rb") as opened:
        same(torchasdf.open(opened)["dq"][3], wanted["dq"][3])


@pytest.mark.parametrize("dtype", IMAGES)
def test_images_of_every_type(tmp_path, dtype):
    for shape in [(3, 300, 700), (1,), (4, 1, 3), (0, 3)]:
        hdu = image("A", numbers(shape, dtype))
        path = save(tmp_path / "a.fits", [hdu], {"a": hdu.data})
        dataset = torchasdf.open(path)["a"]
        with asdf_in_fits.open(path) as file:
            array = np.asarray(file["a"]) if 0 not in shape else np.zeros(shape, dtype)
            same(dataset[...], array)
            same(dataset[::2], array[::2])


def table_of(rows, generator, columns=COLUMNS):
    """A table with columns of every type, some of which have an array in each row."""
    shapes = [(), (3,), (2, 3), (1,)]
    picked = [(f"c{i}", kind, shapes[generator.integers(4)]) for i, kind in enumerate(columns)]
    table = np.zeros(rows, picked)
    for i, (name, kind, shape) in enumerate(picked):
        if kind[0] == "S":
            words = np.array([b"", b"a", b"abcdefg", b"a c"])
            table[name] = generator.choice(words, (rows, *shape))
        else:
            table[name] = numbers((rows, *shape), kind, i)
    return table


@pytest.mark.parametrize("seed", range(4))
def test_tables(tmp_path, seed):
    generator = np.random.default_rng(seed)
    table = table_of([20, 1, 700, 0][seed], generator)
    hdu = fits.BinTableHDU(table, name="T")
    path = save(tmp_path / "a.fits", [hdu], {"t": hdu.data})
    file = torchasdf.open(path, "numpy")
    dataset = file["t"]
    assert dataset.shape == table.shape
    same_table(dataset[...], table)
    same_table(dataset[1::3], table[1::3])
    with asdf_in_fits.open(path) as other:
        for name in table.dtype.names:
            if table[name].dtype.kind != "S":
                same(dataset[name][...], other["t"][name])
    same(dataset["c0"][3:9], table["c0"][3:9])
    # The same as an ASDF file of its own, where such numbers and texts have other bytes.
    for i, how in enumerate([{}, {"compression": "lz4"}, {"inline": True}]):
        if seed == 3 and i == 2:
            continue
        torchasdf.write(tmp_path / "b.asdf", file.tree, overwrite=True, **how)
        same_table(torchasdf.open(tmp_path / "b.asdf", "numpy")["t"][...], table)
        if i < 2:
            with asdf.open(tmp_path / "b.asdf") as other:
                assert np.array_equal(other["t"], table)
    torchasdf.write(tmp_path / "b.asdf", {"one": dataset["c4"], "two": dataset["c13"]}, overwrite=True)
    with asdf.open(tmp_path / "b.asdf") as other:
        assert np.array_equal(other["one"], table["c4"])
        assert np.array_equal(other["two"], table["c13"])


def test_a_copy_as_an_asdf_file(cube, tmp_path):
    path, wanted = cube
    for how in ({}, {"compression": "zlib"}, {"external": ["dq", "data"]}):
        torchasdf.write(tmp_path / "copy.asdf", torchasdf.open(path).tree, overwrite=True, **how)
        with asdf.open(tmp_path / "copy.asdf") as file:
            found = {"data": file["data"], "dq": file["dq"], "slits/0/data": file["slits"][0]["data"]}
            for name, array in found.items():
                assert array.dtype == wanted[name].dtype.newbyteorder(array.dtype.byteorder)
                assert np.array_equal(array, wanted[name])


def test_blocks_of_the_file_inside(tmp_path):
    """They can be packed, and one at the end can be open."""
    path = tmp_path / "a.fits"
    data = numbers((200, 300), "f4")
    for how in ({"all_array_compression": "lz4"}, {"all_array_compression": "zlib"}, {"stream": True}):
        inside = tmp_path / "a.asdf"
        if "stream" in how:
            torchasdf.write(inside, {"a": data}, stream="a", overwrite=True)
        else:
            asdf.AsdfFile({"a": data}).write_to(inside, **how)
        cells = np.frombuffer(inside.read_bytes(), "u1")[None]
        column = fits.Column("ASDF_METADATA", f"{cells.size}B", array=cells)
        table = fits.BinTableHDU.from_columns([column], name="ASDF")
        for hdus in ([table], [table, image("LAST", data)], [fits.ImageHDU(cells[0], name="ASDF")]):
            fits.HDUList([fits.PrimaryHDU(data), *hdus]).writeto(path, overwrite=True)
            file = torchasdf.open(path)
            same(file["a"][...], data)
            same(file["a"][100:150, 7], data[100:150, 7])
            assert file.check() == []
            with pytest.raises(ValueError, match="has an end"):
                torchasdf.append(path, data)


def test_objects(tmp_path):
    from astropy.modeling.models import Shift, Tabular1D

    points = numbers((50,), "f8")
    hdu = image("A", points)
    transform = Tabular1D(np.arange(50.0), points) | Shift(3)
    path = save(tmp_path / "a.fits", [hdu], {"a": hdu.data, "transform": transform})
    assert torchasdf.open(path).object("transform")(7.5) == transform(7.5)


def inside(tree):
    """The ASDF in a FITS file for a tree in YAML."""
    head = "#ASDF 1.0.0\n#ASDF_STANDARD 1.6.0\n%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n--- !core/asdf-1.1.0\n"
    cells = np.frombuffer(f"{head}{tree}\n...\n".encode(), "u1")[None]
    column = fits.Column("ASDF_METADATA", f"{cells.size}B", array=cells)
    return fits.BinTableHDU.from_columns([column], name="ASDF")


def source(name):
    return f"!core/ndarray-1.1.0 {{source: '{name}', datatype: float32, byteorder: big, shape: [3]}}"


def test_which_hdu_a_source_is(tmp_path):
    arrays = numbers((6, 3), "f4")
    hdus = [
        fits.PrimaryHDU(arrays[0]),
        image("sci", arrays[1]),
        fits.ImageHDU(arrays[2]),
        image("A,1", arrays[3]),
        image("SCI", arrays[4], 7),
        image("TWICE", arrays[5]),
        image("TWICE", arrays[5]),
    ]
    names = ["PRIMARY,1", "SCI,1", "2", "A,1,1", "sci,7", "TWICE,1", "SCI,2", "8", "SCI", "SCI,x", ""]
    tree = "\n".join(f"a{i}: {source('fits:' + name)}" for i, name in enumerate(names))
    path = tmp_path / "a.fits"
    fits.HDUList([*hdus, inside(tree)]).writeto(path)
    file = torchasdf.open(path)
    for i in range(5):
        same(file[f"a{i}"][...], arrays[i])
    with pytest.raises(OSError, match="several of them"):
        file["a5"]
    for i in (6, 7, 8, 9, 10):
        with pytest.raises(OSError, match="does not have"):
            file[f"a{i}"]
    assert file.tree["a5"]["source"] == "fits:TWICE,1"
    assert list(file.arrays()) == [f"a{i}" for i in range(5)]


def test_many_hdus_on_a_server(tmp_path, monkeypatch):
    memory = pytest.importorskip("fsspec").filesystem("memory")
    hdus = [image("SLIT", numbers((100, 100), "f4", i), i) for i in range(1, 301)]
    path = save(tmp_path / "a.fits", hdus, {"all": [hdu.data for hdu in hdus]})
    memory.pipe("/many.fits", path.read_bytes())
    asked = []
    read = type(memory).cat_file

    def cat_file(self, path, start=None, end=None, **how):
        asked.append((start, end))
        return read(self, path, start, end, **how)

    monkeypatch.setattr(type(memory), "cat_file", cat_file)
    file = torchasdf.open("memory://many.fits")
    same(file["all/299"][...], hdus[-1].data)
    assert 0 < len(asked) < 30, asked


def test_what_only_torchfits_reads(tmp_path):
    data = numbers((30, 40), "i2")
    blank = image("BLANK", data)
    blank.header["BLANK"] = -1
    ragged = np.empty(2, object)
    ragged[:] = [np.arange(3), np.arange(5)]
    hdus = {
        "BLANK": blank,
        "PACKED": fits.CompImageHDU(data, name="PACKED"),
        "EMPTY": fits.ImageHDU(name="EMPTY"),
        "BITS": fits.BinTableHDU.from_columns([fits.Column("x", "9X", array=np.ones((2, 9), bool))], name="BITS"),
        "RAGGED": fits.BinTableHDU.from_columns([fits.Column("x", "PJ()", array=ragged)], name="RAGGED"),
        "TIMES": fits.BinTableHDU.from_columns([fits.Column("x", "D", bscale=2.0, array=np.arange(2.0))], name="TIMES"),
        "TEXT": fits.TableHDU.from_columns([fits.Column("x", "I4", array=np.arange(2))], name="TEXT"),
    }
    tree = "\n".join(f"{name}: {source(f'fits:{name},1')}" for name in hdus)
    path = tmp_path / "a.fits"
    fits.HDUList([fits.PrimaryHDU(), *hdus.values(), inside(tree)]).writeto(path)
    file = torchasdf.open(path)
    for name in hdus:
        with pytest.raises(NotImplementedError, match="torchfits"):
            file[name]
    assert file.arrays() == {}
    fits.HDUList([fits.PrimaryHDU(data)]).writeto(path, overwrite=True)
    with pytest.raises(NotImplementedError, match="has no ASDF in it. torchfits"):
        torchasdf.open(path)


def test_files_that_end_too_early(cube):
    path, _ = cube
    whole = path.read_bytes()
    # The last HDU has the ASDF, and zeros behind it.
    end = len(whole.rstrip(b"\0"))
    for size in [*range(0, end, 1999), end - 1]:
        with pytest.raises((OSError, NotImplementedError)):
            torchasdf.open(whole[:size])
    # Somebody has cut it off within the last image, behind the ASDF.
    data = numbers((300, 400), "f4")
    hdus = [fits.PrimaryHDU(), inside(f"a: {source('fits:A,1')}"), image("A", data)]
    fits.HDUList(hdus).writeto(path, overwrite=True)
    file = torchasdf.open(path.read_bytes()[:-100_000])
    with pytest.raises(NotImplementedError, match="ends before"):
        file["a"]


def test_another_file_in_its_place(cube, tmp_path):
    path, wanted = cube
    file = torchasdf.open(path)
    hdus = [image("DQ", wanted["dq"] + 1), image("SCI", wanted["data"] + 1)]
    save(tmp_path / "new.fits", hdus, {"data": hdus[1].data, "dq": hdus[0].data})
    (tmp_path / "new.fits").replace(path)
    same(file["data"][...], wanted["data"] + 1)
    hdus = [image("SCI", wanted["data"].astype("f8"))]
    save(path, hdus, {"data": hdus[0].data})
    with pytest.raises(OSError, match="another array"):
        file["data"][...]


def hdu(kind, axes, data, **cards):
    """An HDU that Astropy would not write like that."""
    lens = {f"NAXIS{i + 1}": len for i, len in enumerate(axes)}
    cards = {"XTENSION": kind, "NAXIS": len(axes), **lens, "PCOUNT": 0, "GCOUNT": 1, **cards}
    return fits.Header(list(cards.items())).tostring().encode() + data.ljust(-(-len(data) // 2880) * 2880, b"\0")


def test_what_other_programs_write(tmp_path):
    """Cells with more elements than their shape has, columns without names, and texts that end with zeros."""
    rows = np.zeros(2, [("a", ">i4", 6), ("b", "S6"), ("c", ">f8"), ("d", "S6"), ("e", "u1")])
    rows["a"] = np.arange(12).reshape(2, 6)
    rows["b"], rows["c"], rows["d"], rows["e"] = [b"ab\0\0  ", b"x y   "], [1, 2], b"abcdef", [0, 200]
    names = {"TTYPE1": "a", "TTYPE2": "it's", "TTYPE4": "d", "TTYPE5": "e"}
    forms = {f"TFORM{i + 1}": form for i, form in enumerate(["6J", "6A", "D", "6A", "B"])}
    dims = {"TDIM1": "(2,2)", "TDIM2": "(9,9)", "TDIM4": "( 2, 3 )", "TZERO5": -128, "TSCAL1": 1.0}
    size = rows.dtype.itemsize
    table = hdu("BINTABLE", (size, 2), rows.tobytes(), BITPIX=8, TFIELDS=5, EXTNAME="T", **names, **forms, **dims)
    scaled = hdu("IMAGE", (2, 1), bytes([1, 0, 0, 2]), BITPIX=16, EXTNAME="S", BSCALE=0.5, BZERO=0)
    fine = hdu("IMAGE", (2, 1), bytes([1, 0, 0, 2]), BITPIX=16, EXTNAME="F", EXTVER=3, BSCALE=1, BZERO=3.2768e4)
    path = tmp_path / "a.fits"
    tree = "\n".join(f"{name}: {source(f'fits:{name},{version}')}" for name, version in [("T", 1), ("S", 1), ("F", 3)])
    fits.HDUList([fits.PrimaryHDU(), inside(tree)]).writeto(path)
    file = torchasdf.open(path.read_bytes() + table + scaled + fine, "numpy")
    table = file["T"][...]
    assert list(table) == ["a", "it's", "col3", "d", "e"]
    assert table["a"].tolist() == [[[0, 1], [2, 3]], [[6, 7], [8, 9]]]
    assert table["it's"].tolist() == ["ab", "x y"]
    assert table["d"].tolist() == [["ab", "cd", "ef"]] * 2
    same(table["e"], np.array([-128, 72], "i1"))
    same(file["F"][...], np.array([[33024, 32770]], "u2"))
    with pytest.raises(NotImplementedError, match="multiplied.*torchfits"):
        file["S"]
