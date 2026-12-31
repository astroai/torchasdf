"""Small files to begin with: `python fuzz/seeds.py FOLDER`."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tests"))

import numpy as np
import pytest

import torchasdf
from test_arrays import PACKINGS, numbers, pieces_of, write
from test_random import anything

folder = pathlib.Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
table = np.zeros(20, [("id", ">i8"), ("name", "S7"), ("place", "<f4", (2, 3)), ("in", [("x", "<U2")])])
image = numbers((12, 10), "<f4")
trees = {
    "image": {"a": image, "b": image.T, "c": image[::-2, 3:]},
    "table": {"t": table, "m": np.ma.array(np.arange(9), mask=np.arange(9) > 5)},
}
with pytest.MonkeyPatch.context() as patch:
    pieces_of(patch, 101)
    for packing in PACKINGS:
        for name, tree in trees.items():
            write(folder / f"{name}_{packing}", tree, packing, all_array_storage="internal")
write(folder / "inline", {"a": image, "b": np.array(["a", "bc"]), "c": np.arange(5)}, all_array_storage="inline")
generator = np.random.default_rng(0)
for i in range(60):
    tree = {f"key{j}": anything(generator) for j in range(3)}
    torchasdf.write(
        folder / f"tree_{i}", tree, inline=i % 2 == 0, compression=PACKINGS[i % 7 % len(PACKINGS)], overwrite=True
    )
