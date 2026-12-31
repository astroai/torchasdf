"""What `write` makes of objects that belong to other libraries."""

import sys


def take(value):
    """A plain value of Python, or `(memory, about, mask)` for an array.

    `memory` is something that shares its numbers, and says itself what they are. If `about` is not None, the elements
    are no plain numbers, and it has their type, whether the highest byte comes first, and the shape. Then `memory` has
    the bytes of all of them. The answer is None for something that is not known here, and `NotImplemented` for what
    only the library asdf could know.
    """
    if (torch := sys.modules.get("torch")) and isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise TypeError(f"a tensor with the layout {value.layout} has no place for all numbers. to_dense() has")
        return value.detach().cpu(), None, None
    if numpy := sys.modules.get("numpy"):
        if isinstance(value, numpy.generic):
            if isinstance(plain := value.item(), bool | int | float | complex | str):
                return plain
            raise TypeError(f"ASDF has no type for {type(value).__name__}")
        if isinstance(value, numpy.ndarray):
            return of_numpy(numpy, value)
    if (jax := sys.modules.get("jax")) and isinstance(value, jax.Array):
        # It can be on another device, or on several.
        return value if value.devices() == {jax.devices("cpu")[0]} else numpy.asarray(value), None, None
    return None


def of_numpy(numpy, array):
    mask = None
    if type(array) is numpy.ma.MaskedArray:
        mask = None if array.mask is numpy.ma.nomask else array.mask
        array = array.data
    # Other classes mean more than their numbers, such as those with units.
    if type(array) not in (numpy.ndarray, numpy.memmap, numpy.recarray, numpy.matrix):
        return NotImplemented
    array = numpy.asarray(array)
    of, is_big = type_of(array.dtype)
    if isinstance(of, str):
        return array, None, mask
    shape = array.shape
    if array.dtype.names is not None:
        from numpy.lib import recfunctions

        # Without bytes between the fields that mean nothing.
        array = recfunctions.repack_fields(array, recurse=True)
    memory = numpy.ascontiguousarray(array).reshape(-1)
    memory = memory.view("u1") if array.dtype.itemsize else numpy.empty(0, "u1")
    if array.dtype.kind == "S" and memory.max(initial=0) > 127:
        raise ValueError("texts of bytes are ASCII in ASDF, and these have other letters. Make them str")
    return memory, (of, is_big, shape), mask


def type_of(dtype):
    """The name of a type, a name and a length for texts, or a list with name, type, order and shape of all fields. And
    whether the highest byte comes first."""
    is_big = dtype.byteorder == ">" or dtype.byteorder == "=" and sys.byteorder == "big"
    if dtype.names is not None:
        fields = []
        for name in dtype.names:
            field, shape = dtype[name].subdtype or (dtype[name], ())
            fields.append((name, *type_of(field), shape))
        return fields, is_big
    match dtype.kind:
        case "U":
            return ("ucs4", dtype.itemsize // 4), is_big
        case "S":
            return ("ascii", dtype.itemsize), is_big
        case "b" | "i" | "u" | "f" | "c" if dtype.itemsize <= (16 if dtype.kind == "c" else 8):
            return dtype.name, is_big
        case "M" | "m":
            raise TypeError(f"ASDF has no type for {dtype}, but astropy.time.Time and TimeDelta can be written")
    raise TypeError(f"ASDF has no type for {dtype}")
