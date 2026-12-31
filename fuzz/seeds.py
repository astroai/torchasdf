"""Small files to begin with: `python fuzz/seeds.py FOLDER`."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tests"))

import numpy as np
import pytest

import torchasdf
from test_arrays import PACKINGS, numbers, pieces_of, write
from test_fits import fits, image, inside, save, source, table_of
from test_random import anything

folder = pathlib.Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
table = np.zeros(20, [("id", ">i8"), ("name", "S7"), ("place", "<f4", (2, 3)), ("in", [("x", "<U2")])])
pixels = numbers((12, 10), "<f4")
trees = {
    "image": {"a": pixels, "b": pixels.T, "c": pixels[::-2, 3:]},
    "cube": {"a": np.asfortranarray(numbers((5, 9, 7), ">i2")), "b": np.asfortranarray(numbers((40, 60), "u1"))},
    "table": {"t": table, "m": np.ma.array(np.arange(9), mask=np.arange(9) > 5)},
}
with pytest.MonkeyPatch.context() as patch:
    pieces_of(patch, 101)
    for packing in PACKINGS:
        for name, tree in trees.items():
            write(folder / f"{name}_{packing}", tree, packing, all_array_storage="internal")
write(folder / "inline", {"a": pixels, "b": np.array(["a", "bc"]), "c": np.arange(5)}, all_array_storage="inline")
generator = np.random.default_rng(0)
for i in range(60):
    tree = {f"key{j}": anything(generator) for j in range(3)}
    torchasdf.write(
        folder / f"tree_{i}", tree, inline=i % 2 == 0, compression=PACKINGS[i % 7 % len(PACKINGS)], overwrite=True
    )

for seed in range(6):
    generator = np.random.default_rng(seed)
    hdus = [image("SCI", numbers((3, 5), ["i1", "u2", "f4", "i8", "u4", "f8"][seed]), seed)]
    hdus.append(fits.BinTableHDU(table_of(3, generator, [["i2", "?", "S4"], ["u4", "c8", "S1"]][seed % 2]), name="T"))
    save(folder / f"fits_{seed}", hdus, {"a": hdus[0].data, "t": hdus[1].data, "b": pixels})
hdus = [fits.PrimaryHDU(pixels), inside(f"a: {source('fits:PRIMARY,1')}\nb: {source('fits:0')}")]
fits.HDUList(hdus).writeto(folder / "fits_first", overwrite=True)
# Trees that lead back to themselves, and lines that are not far enough to the right.
text = """a: &a !thing
  inverse: &b {inverse: *a, data: !core/ndarray-1.1.0 [1, 2]}
b: *b
c: [1, 2,
3]
d: {e: "f
 g", h: *b,
i: 'j'}
k: !!omap
- l: &l [*l]
- m: 1
n: {14.0: !!binary Q09OVkVSR0U=, 1.0e-7: !!binary "a b", ~: 1, 2026-01-02: 2, .nan: 3, !!binary Q09O: 4}
o: !!set {x, 3, 2.5}
"""
head = "#ASDF 1.0.0\n#ASDF_STANDARD 1.6.0\n%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n--- !core/asdf-1.1.0\n"
(folder / "around").write_text(f"{head}{text}...\n")
