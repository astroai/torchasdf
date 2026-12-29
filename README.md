# torchasdf

Arrays of [ASDF](https://asdf-standard.readthedocs.io) files straight into tensors of PyTorch and JAX. The images of the
Roman Space Telescope are such files. A cutout unpacks only the pieces of the image that it touches. torchasdf is
written in Rust, and needs neither the library asdf nor NumPy. It does not write files.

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

From a server, the first cutout of that file of 207 MB brings 9 MB, and the header 0.2 MB.

A piece of LZ4 stays in memory once it was needed twice, and a block of zlib or bzip2, which has only one piece, at
once. `torchasdf.keep_unpacked(bytes)` sets how much memory they can take, which is 256 MB otherwise.

## What it reads

- Blocks without compression, and with `lz4`, `zlib` and `bzp2`, also streamed ones, and arrays in the tree itself
- Whole numbers, floats with 16, 32 and 64 bits, complex numbers, texts and records, in both orders of bytes, and with
  any strides. `file["table"]["column"]` is one field of records, and `file["table"][:10]` a dict with all of them.
- The tree, with the same types of numbers, days and texts as in the library asdf: `file.tree`, or a part by its path.
  Objects with a tag of their own, such as `!time/time-1.4.0`, stay as the dicts, lists and texts that are in the file.
  `file.tag(path)` has the tag.
- `dataset.mask` is the mask of an array. The numbers are as they are in the file.

It does not read blocks in other files, ASDF within FITS, the other compressions that plugins of asdf add, and arrays
that repeat the same bytes (strides of 0). It says so in an error.

## What you can rely on

- Numbers never change silently. All 181 arrays of an image, a mosaic and a segmentation of Roman were compared bit by
  bit with those of asdf, and the tests do so with files of all types.
- A damaged file gives an error, or the numbers that are in it. `file.check()` compares the blocks with their checksums.
- One call reads one version of the file, also while another program writes to it. If the array has another shape or
  type since the file was opened, that is an error.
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
    python fuzz/seeds.py fuzz/corpus/file && cargo +nightly fuzz run file -- -max_len=20000 -rss_limit_mb=4000
