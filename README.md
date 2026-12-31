# torchasdf

Arrays of [ASDF](https://asdf-standard.readthedocs.io) files straight into tensors of PyTorch and JAX. The images of the
Roman Space Telescope are such files, and those of Webb are FITS files with ASDF in them. A cutout unpacks only the
pieces of the image that it touches. It also writes ASDF files. torchasdf is written in Rust, and needs neither the
library asdf nor NumPy.

```python
import torchasdf

file = torchasdf.open("r0100601001001001001_0001_wfi01_f213_cal.asdf")  # or a URL, "s3://…", bytes, an open file
file["roman/meta/exposure/type"]  # 'WFI_IMAGE'
data = file["roman/data"]  # nothing is read yet
data.shape, data.dtype, data.compression  # (4088, 4088), 'float32', 'lz4'

data[1000:1256, 2000:2256]  # a tensor
data[[7, 3, 9]]  # rows
data.crops([[0, 0], [700, 90]], (256, 256))  # (2, 256, 256), for any number of places

# An image with its errors and flags, in one go
file.crops(["roman/data", "roman/err", "roman/dq"], starts, (256, 256))

# A file of Webb is the same. The images and tables that its tree names are the HDUs of the FITS file
torchasdf.open("jw01366021001_02101_00001-seg001_nis_cal.fits").crops(["data", "err", "dq"], starts, (32, 32))

# On a GPU, with a number in the place of whatever has no value
data.read((slice(0, 256), slice(0, 256)), device="cuda", fill=0)

# A copy of the file with other numbers
tree = file.tree
tree["roman"]["data"] = model(data[...])
torchasdf.write("new.asdf", tree, compression="lz4")
```

## Speed

One calibrated image of Roman, 4088 × 4088 pixels in LZ4, in the memory of the system, on 4 threads of a 2.3 GHz Xeon.
The times are milliseconds, and those of asdf 6.0 include that it opens the file, which takes it 12.

| | asdf | torchasdf |
| --- | ---: | ---: |
| open | 12 | 1.5 |
| the whole image | 106 | 5.6 |
| the image, its errors and its flags | 202 | 11 |
| a cutout of 256 × 256 | 87 | 0.8 |
| 256 random cutouts of 128 × 128 | | 4.6 |
| the same cutout again | | 0.01 |

Writing an image of that size with its errors and flags, 159 MB of made-up numbers, on 4 threads of a 2.1 GHz Xeon:

| | asdf | torchasdf |
| --- | ---: | ---: |
| without compression | 315 | 145 |
| in LZ4 | 364 | 210 |
| in LZ4, without checksums | | 67 |
| in zlib | 6890 | 1680 |
| a copy of a file in LZ4 with one other word in its tree | 491 | 44 |
| reading its image with 0 where the flags say so | 126 | 15 |

Files of Webb on 4 threads of a 2.3 GHz Xeon, with stdatamodels 6.1 and Astropy 8.0. Astropy alone knows nothing of the
tree. The first four lines are of a file of NIRSpec with images of 155 × 28 × 1272 pixels, and the last one is of a file
with 464 images.

| | stdatamodels | Astropy | torchasdf |
| --- | ---: | ---: | ---: |
| open | 224 | 0.6 | 3.3 |
| the image | 254 | 6.3 | 6.0 |
| the image, its errors and its flags | 244 | 21 | 12 |
| 256 random cutouts of 16 × 16 × 16 | | 3.8 | 1.0 |
| open a file with 464 images | 2400 | | 75 |

Many reference files have the columns of an image one after the other, and not its rows. A whole image of that kind, with
4096 × 4096 numbers of 4 bytes, takes 12 ms, and asdf 140.

From a server, the first cutout of the file of Roman, which has 207 MB, brings 9 MB, and the header 0.2 MB. A file of
Webb with 464 images opens with 17 requests, and one with a few large images takes about two for each of them.

A piece of LZ4 stays in memory once it was needed twice, and a block of zlib or bzip2, which has only one piece, at
once. `torchasdf.keep_unpacked(bytes)` sets how much memory they can take, which is 256 MB otherwise. Nothing stays while
the times of a file do not tell yet whether somebody changes it again, so the first reads of a new file are slower. That
is over after 20 milliseconds on the usual file systems of Linux, after three seconds on macOS, and after a minute on
network disks. On Windows, nothing stays at all.

## What it reads

- Blocks without compression, and with `lz4`, `zlib`, `bzp2`, `lz4f`, `zstd` and `blsc`, also streamed ones, those in
  other files, and arrays in the tree itself
- Whole numbers, floats with 16, 32 and 64 bits, complex numbers, texts and records, in both orders of bytes, and with
  any strides. `file["table"]["column"]` is one field of records, and `file["table"][:10]` a dict with all of them.
- ASDF within FITS, as Webb has it, with the images and tables of the FITS file that the tree names, such as
  `fits:SCI,1`. For everything else that FITS has, such as compressed images, scaled numbers and files without ASDF in
  them, there is [torchfits](https://github.com/astroai/torchfits), and the error says so.
- The tree, with the same types of numbers, days, texts, bytes and sets as in the library asdf: `file.tree`, or a part by
  its path, which has the keys as `str` gives them, such as `file["fits/14.0/matrix"]`.
  Something with a tag of its own, such as `!time/time-1.4.0`, is a `TaggedDict`, `TaggedList` or `TaggedStr`: what is in
  the file, with its `tag`. `file.follow(path)` has what a reference to another file stands for. A tree can lead back to
  itself, as those of Webb do where a transform is the inverse of its inverse.
- `file.arrays()` has all arrays by their paths, also those with several. Only if a file has so many paths that nobody
  could list them, each list and each map in the tree counts once.
- `file.object(path)` is the object of Astropy, gwcs or roman_datamodels that belongs to a tag: a `Time`, a `Quantity`,
  a `WCS`, a whole image of Roman. The library asdf makes it, and needs the extension for it, such as asdf-astropy.

`torchasdf.open(path, "jax", device="cuda:1")` gives arrays of JAX on that device. "torch" is what it does without a
name, and there are "numpy", and None for arrays that any library can take. For JAX a device can also be one of
`jax.devices()` or a sharding, which spreads an array over several of them. All tensors are memory of their own, so one
can change them and ask for gradients, and a `Masked` goes through `jax.jit`.

Numbers come as they are in the file. `read(..., masked=True)` also has the mask of the array, as a tensor that is true
where there is no value, and `read(..., fill=0)` puts a number there. `dataset.mask` is what the file says about it.

A file on a server can name others on the same server, or at `https://`, and never one on your machine.

## What it writes

`torchasdf.write(target, tree)` takes a path, an address such as `s3://…`, or an open file. The tree is a dict with
whatever ASDF has, also bytes and sets, and

- tensors and arrays of PyTorch, JAX and NumPy, on any device, also masked ones and records
- the arrays of other files. Their blocks are copied as they are, without unpacking them, and arrays that share a block
  still do.
- all objects that the library asdf knows, if it is installed

| | |
| --- | --- |
| `compression="lz4"` | one of the names above, None, or a dict of them by paths: `{"": "lz4", "roman/dq": "zlib"}` |
| `level=9` | for `zlib`, `bzp2` and `zstd` |
| `inline=["meta/matrix"]` | arrays in the tree itself, or True for all |
| `external=["cube"]` | arrays in files of their own beside this one, or True for all |
| `stream="rows"` | an array that can grow: `torchasdf.append("a.asdf", more)` adds rows to it later |
| `overwrite=True` | replace a file, which can be the one that the arrays come from |
| `checksums=False` | leave out the MD5 of the blocks, which takes most of the time |

A new file has its name only when it is complete, so nobody ever reads half of one. torchasdf does not compare the tree
with schemas, as the library asdf does. A file of roman_datamodels can do that with `validate()`.

## What it does not do

It does not write ASDF within FITS: a copy of a file of Webb is an ASDF file. Arrays that repeat the same bytes (strides
of 0) are an error. There is no change of a file in its place, apart from rows for a stream.

## What you can rely on

- Numbers never change silently. The arrays of real files were compared bit by bit: 181 of an image, a mosaic and a
  segmentation of Roman and 1,500 of 198 reference files of Webb and Roman with those of asdf, and all of 58 files of
  Webb, of 22 kinds, with those of stdatamodels. The tests do so with files of all types, and with random ones that
  either library has written.
- A damaged file gives an error, or the numbers that are in it. `file.check()` compares the blocks with their checksums.
- One call reads one version of the file, also while another program writes to it. If the array has another shape or
  type since the file was opened, that is an error, and so is a copy from a file that has changed. macOS does not tell
  that a write over the bytes of a file is under way, and neither do many network disks, so a read can have some of the
  old ones and some of the new ones there. A new file in the place of the old one, as `write` makes it, is safe
  everywhere. Windows can refuse that to other programs for a moment while somebody opens the old one, and they have to
  try again.
- Files and datasets can go to other processes, so that they work in a `DataLoader` with workers.

## Install

It is not on PyPI. `pip install .` needs Rust 1.89 and a compiler for C. `sh module/wheels.sh FOLDER` builds wheels for
Linux, macOS and Windows, for Python 3.11 and later. Files from servers need `fsspec`, with `aiohttp` for `https://` or
`s3fs` for `s3://`.

## Rust

The crate `torchasdf` works without Python, see `src/lib.rs`. With the feature `python`, `torchasdf::python::register`
adds the classes to another extension module. The memory of the tensors, files, servers and threads come from
[bolide](https://github.com/astroai/bolide), of which all crates in a module have to name the same commit.

## Develop

    pip install maturin && maturin develop --release && pytest
    cargo clippy --all-targets --all-features -- -D warnings && cargo fmt --check
    ruff check . && ruff format --check .
    python fuzz/seeds.py fuzz/corpus/file && cargo +nightly fuzz run file -- -max_len=24000 -rss_limit_mb=4000
