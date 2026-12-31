"""Objects of Astropy and of others, for which the library asdf has extensions."""

import subprocess
import sys

import asdf
import numpy as np
import pytest
import torch

import torchasdf
from test_arrays import same
from test_write import read, write

pytest.importorskip("asdf_astropy")

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.modeling import models
from astropy.table import Table
from astropy.time import Time, TimeDelta


def things():
    shift = models.Shift(1.0) & models.Shift(2.0) | models.Rotation2D(30) | models.Pix2Sky_TAN()
    return {
        "time": Time(["2026-01-01", "2027-01-01T00:00:01"], scale="tdb"),
        "span": TimeDelta(3 * u.s),
        "flux": np.arange(12.0).reshape(3, 4) * u.Jy,
        "one": 5 * u.km / u.s,
        "unit": u.erg / u.s,
        "sky": SkyCoord([1, 2] * u.deg, [3, 4] * u.deg),
        "model": shift | models.Scale(2) & models.Scale(3),
        "table": Table({"a": np.arange(5), "b": np.arange(5.0) * u.m, "c": ["x", "y", "z", "é", ""]}),
    }


def alike(one, other):
    assert type(one) is type(other)
    match one:
        case SkyCoord():
            assert (one.ra == other.ra).all() and (one.dec == other.dec).all()
        case Table():
            assert one.colnames == other.colnames
            assert all((one[name] == other[name]).all() for name in one.colnames)
        case u.UnitBase():
            assert one == other
        case _ if hasattr(one, "param_names"):
            assert one(1.0, 2.0) == other(1.0, 2.0)
        case _:
            assert np.all(one == other)
            assert getattr(one, "scale", None) == getattr(other, "scale", None)


@pytest.mark.parametrize("name", things())
def test_there_and_back(tmp_path, name):
    made = things()[name]
    torchasdf.write(tmp_path / "a.asdf", {"other": np.arange(3), "deep": [{"made": made}]})
    alike(read(tmp_path / "a.asdf")["deep"][0]["made"], made)
    file = torchasdf.open(tmp_path / "a.asdf")
    alike(file.object("deep/0/made"), made)
    assert file.tag("deep/0/made")
    # A copy is still one, and also the object of one of the library asdf.
    torchasdf.write(tmp_path / "b.asdf", file.tree)
    alike(read(tmp_path / "b.asdf")["deep"][0]["made"], made)
    write(tmp_path / "c.asdf", {"made": made}, "zlib")
    alike(torchasdf.open(tmp_path / "c.asdf").object("made"), made)


def test_files_of_an_older_version(tmp_path):
    tree = {name: things()[name] for name in ("time", "flux", "one", "unit")}
    asdf.AsdfFile(tree | {"long": asdf.IntegerType(2**80)}, version="1.5.0").write_to(tmp_path / "a.asdf")
    file = torchasdf.open(tmp_path / "a.asdf")
    assert file.tag("time") == "tag:stsci.edu:asdf/time/time-1.1.0"
    new = {"more": np.arange(3), "day": Time("2026-01-01"), "longer": 2**90, **file.tree}
    torchasdf.write(tmp_path / "b.asdf", new)
    found = read(tmp_path / "b.asdf")
    for name, made in tree.items():
        alike(found[name], made)
        alike(file.object(name), made)
    alike(found["day"], new["day"])
    assert (int(found["long"]), int(found["longer"])) == (2**80, 2**90)
    same(found["more"], new["more"])


def test_an_array_with_units_is_a_tensor_too(tmp_path):
    torchasdf.write(tmp_path / "a.asdf", {"flux": things()["flux"]}, compression={"flux": "lz4"})
    file = torchasdf.open(tmp_path / "a.asdf")
    assert file["flux/value"].compression == "lz4"
    same(file["flux/value"][1], things()["flux"][1].value)
    assert file["flux/unit"] == "Jy"
    # And the other way: a tensor gets a unit without the library asdf.
    unit = torchasdf.TaggedStr("Jy", "tag:stsci.edu:asdf/unit/unit-1.0.0")
    flux = torchasdf.TaggedDict({"value": torch.arange(3.0), "unit": unit}, "tag:stsci.edu:asdf/unit/quantity-1.2.0")
    torchasdf.write(tmp_path / "b.asdf", {"flux": flux})
    alike(read(tmp_path / "b.asdf")["flux"], np.arange(3, dtype="f4") * u.Jy)


def test_a_file_of_roman(tmp_path):
    models = pytest.importorskip("roman_datamodels.datamodels")
    image = models.ImageModel.create_fake_data(shape=(64, 60))
    image.data = np.random.default_rng(0).normal(size=(64, 60)).astype("f4")
    image.save(tmp_path / "a.asdf")
    file = torchasdf.open(tmp_path / "a.asdf")
    tree = file.tree
    tree["roman"]["data"] = file["roman/data"][...] * 2
    tree["roman"]["meta"]["filename"] = "b.asdf"
    torchasdf.write(tmp_path / "b.asdf", tree, compression="lz4")
    with models.open(tmp_path / "b.asdf") as found:
        assert type(found) is type(image)
        found.validate()
        same(found.data, image.data * 2)
        same(found.dq, image.dq)
        assert found.meta.exposure.start_time == image.meta.exposure.start_time
        assert found.meta.filename == "b.asdf"
    start = file.object("roman/meta/exposure/start_time")
    assert isinstance(start, Time) and start == image.meta.exposure.start_time
    # The same from the objects themselves.
    torchasdf.write(tmp_path / "c.asdf", {"roman": image._instance})
    with models.open(tmp_path / "c.asdf") as found:
        same(found.data, image.data)


def test_a_wcs(tmp_path):
    gwcs = pytest.importorskip("gwcs")
    from astropy.coordinates import ICRS
    from gwcs import coordinate_frames as frames

    detector = frames.Frame2D(name="detector", axes_names=("x", "y"), unit=(u.pix, u.pix))
    sky = frames.CelestialFrame(name="icrs", reference_frame=ICRS(), unit=(u.deg, u.deg))
    model = models.Shift(-5.0) & models.Shift(-6.0) | models.Scale(1e-4) & models.Scale(1e-4) | models.Pix2Sky_TAN()
    model |= models.RotateNative2Celestial(5.0, -70.0, 180.0)
    wcs = gwcs.WCS([(detector, model), (sky, None)])
    torchasdf.write(tmp_path / "a.asdf", {"wcs": wcs})
    file = torchasdf.open(tmp_path / "a.asdf")
    assert file.object("wcs")(3.0, 4.0) == wcs(3.0, 4.0)
    assert read(tmp_path / "a.asdf")["wcs"](3.0, 4.0) == wcs(3.0, 4.0)


def test_without_the_library_asdf(tmp_path):
    code = """
import sys
sys.modules["asdf"] = None
import datetime, numpy, torch, torchasdf
torchasdf.write("a.asdf", {"a": torch.arange(3), "b": [1, 1j, 2**70, datetime.date(2026, 1, 1)], "c": numpy.arange(2)})
file = torchasdf.open("a.asdf")
assert file["a"][...].tolist() == [0, 1, 2]
for call in (lambda: torchasdf.write("b.asdf", {"a": torchasdf}), lambda: file.object("b")):
    try:
        call()
    except (TypeError, ImportError) as error:
        assert "install" in str(error), error
    else:
        raise AssertionError
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
