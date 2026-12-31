"""Random files, written and read here and by the library asdf."""

import datetime

import asdf
import numpy as np
import pytest
import torch

import torchasdf
from test_arrays import PACKINGS, TYPES, numbers, random_index
from test_write import read

LETTERS = list("ab yn01.,:-#'\"\\[]{}&*!|>%@`~=?/<\n\t\r\0\x1b\x85\xa0é\u2028\ufeff😀")


def text(generator):
    words = [
        "",
        "yes",
        "NO",
        "null",
        "~",
        "0x1F",
        "1_000",
        "1e5",
        "1:30",
        ".inf",
        "<<",
        "=",
        "2020-01-01",
        "---",
        "...",
        "0o7",
    ]
    if generator.integers(3) == 0:
        return str(generator.choice(words))
    return "".join(generator.choice(LETTERS, generator.integers(12)))


# Line ends of YAML 1.1, which our parser does not break and fold: it is one for YAML 1.2. The library asdf writes them.
BREAKS = str.maketrans("", "", "\x85\u2028")


def anything(generator, depth=0):
    match generator.integers(14 if depth < 4 else 9):
        case 0:
            return [None, True, False][generator.integers(3)]
        case 1:
            return int(generator.integers(-(2**63), 2**63 - 1)) >> int(generator.integers(64))
        case 2:
            return float(generator.choice([generator.normal(), 1e22, 1e16, 5e-324, -0.0, np.inf, 1.0, 123456789.125]))
        case 3:
            return complex(generator.normal(), generator.choice([0.0, -0.0, 1e-30, -5.0]))
        case 4:
            return datetime.datetime.fromtimestamp(int(generator.integers(0, 2**32)), datetime.UTC).replace(tzinfo=None)
        case 5 | 6:
            return text(generator)
        case 7 | 8:
            shape = tuple(generator.integers(0, 9, generator.integers(4)))
            made = np.asarray(numbers(shape, str(generator.choice(TYPES)), generator.integers(1000)))
            if made.ndim and generator.integers(3) == 0:
                made = made[random_index(generator, shape)] if made.size else made[::-1]
            made = np.asarray(made)
            if generator.integers(4) == 0 and made.ndim:
                made = np.ma.array(made, mask=generator.random(made.shape) < 0.5)
            return made
        case 9 | 10:
            return [anything(generator, depth + 1) for _ in range(generator.integers(6))]
        case _:
            return {text(generator): anything(generator, depth + 1) for _ in range(generator.integers(6))}


def for_asdf(made):
    """The same without what is lost when the library asdf writes it."""
    match made:
        case dict():
            return {key.translate(BREAKS): for_asdf(value) for key, value in made.items()}
        case list():
            return [for_asdf(value) for value in made]
        case str():
            return made.translate(BREAKS)
        case np.ma.MaskedArray():
            # It forgets masks that are False everywhere, and those of arrays whose memory is not in order.
            return made.copy() if made.mask.any() else np.asarray(made)
    return made


def alike(found, made, is_sorted=False):
    """Whether one is the other. An array can be one of ours. The library asdf sorts maps when it writes them."""
    if isinstance(found, torchasdf.Dataset):
        mask = found.mask
        found = found.read(library="numpy", masked=mask is not None)
        if mask is not None:
            found = np.ma.array(found.values, mask=found.mask)
    if isinstance(made, np.ndarray):
        assert np.ma.isMA(found) == np.ma.isMA(made)
        assert found.shape == made.shape and found.dtype.name == made.dtype.name
        np.testing.assert_array_equal(np.ma.getmaskarray(found), np.ma.getmaskarray(made))
        np.testing.assert_array_equal(np.ma.getdata(found), np.ma.getdata(made))
    elif isinstance(made, dict):
        assert list(found) == (sorted(made) if is_sorted else list(made))
        for key, value in made.items():
            alike(found[key], value, is_sorted)
    elif isinstance(made, list):
        assert len(found) == len(made)
        for one, other in zip(found, made):
            alike(one, other, is_sorted)
    else:
        assert type(found) is type(made) and repr(found) == repr(made)


@pytest.mark.parametrize("seed", range(150))
def test_random_trees(tmp_path, seed):
    generator = np.random.default_rng(seed)
    tree = {f"key{i}": anything(generator) for i in range(8)}
    packing = PACKINGS[generator.integers(len(PACKINGS))]
    how = {"inline": bool(generator.integers(2)), "external": bool(generator.integers(4) == 0)}
    torchasdf.write(tmp_path / "a.asdf", tree, compression=packing, **how)
    alike(read(tmp_path / "a.asdf"), tree)
    ours = torchasdf.open(tmp_path / "a.asdf")
    alike({key: ours[key] for key in tree}, tree)
    assert ours.check() == []

    tree = for_asdf(tree)
    asdf.AsdfFile(tree).write_to(tmp_path / "b.asdf", all_array_compression=packing)
    file = torchasdf.open(tmp_path / "b.asdf")
    alike({key: file[key] for key in tree}, tree, True)
    torchasdf.write(tmp_path / "c.asdf", file.tree)
    alike(read(tmp_path / "c.asdf"), tree, True)


def test_random_parts_of_tensors(tmp_path):
    """Tensors with any strides, whose memory is not in order."""
    generator = np.random.default_rng(0)
    whole = torch.arange(6 * 7 * 8 * 5, dtype=torch.int32).reshape(6, 7, 8, 5)
    tree = {}
    for i in range(100):
        index = tuple(
            index if type(index) is int else slice(index.start, index.stop, index.step)
            for index in random_index(generator, whole.shape)
        )
        part = whole[index]
        tree[f"a{i}"] = part.permute(*generator.permutation(part.ndim).tolist())
    torchasdf.write(tmp_path / "a.asdf", tree, compression="lz4")
    found, file = read(tmp_path / "a.asdf"), torchasdf.open(tmp_path / "a.asdf")
    for name, made in tree.items():
        assert torch.equal(file[name][...], made)
        np.testing.assert_array_equal(found[name], made)
