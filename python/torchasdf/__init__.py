"""Reads arrays of ASDF files, and parts of them, straight into tensors of PyTorch and JAX, and writes them.

>>> import torchasdf
>>> file = torchasdf.open("r0100601001001001001_0001_wfi01_f213_cal.asdf")
>>> file["roman/meta/exposure/type"]
'WFI_IMAGE'
>>> data = file["roman/data"]           # nothing is read yet
>>> data[1000:1256, 2000:2256]          # a tensor, and only the pieces around it are unpacked
>>> file.crops(["roman/data", "roman/err"], [[0, 0], [700, 90]], (256, 256))
>>> torchasdf.write("new.asdf", {**file.tree, "mine": data[...] * 2}, compression="lz4")
"""

from ._native import Array, Dataset, File, append, keep_unpacked, open, write
from ._types import Masked, TaggedDict, TaggedList, TaggedStr

__all__ = [
    "Array",
    "Dataset",
    "File",
    "Masked",
    "TaggedDict",
    "TaggedList",
    "TaggedStr",
    "append",
    "keep_unpacked",
    "open",
    "write",
]
