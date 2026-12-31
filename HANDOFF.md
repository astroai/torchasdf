# Handoff: torchasdf

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads
and writes, what it promises, and how to build and test it.

- **What it is.** Arrays of ASDF files, such as the images of the Roman Space Telescope, into tensors and back, in Rust,
  without the library asdf and NumPy. It stands on [bolide](https://github.com/astroai/bolide) at `8ca5861c`.
- **State.** Its tests pass on Linux with x86-64 and ARM, on macOS and on Windows. All 181 arrays of an image, a
  mosaic and a segmentation of Roman equal those of asdf, bit by bit. Random files are the same whether asdf or torchasdf
  has written them, and whichever reads them. It is not on PyPI.

## Decisions

- Version 1.6.0 of the standard, unless something in the tree has a tag that the library asdf knows only in 1.5.0.
- No schemas. The library asdf has them, and `file.object` and roman_datamodels go through it.
- Objects of Astropy also go through the library asdf, both ways, so their tags and versions are never ours to follow.
- A copy keeps blocks packed, with their checksums. Only another `compression` unpacks them.

## Open

1. ASDF within FITS, as from Webb, needs torchfits 2.0. Arrays that repeat the same bytes (strides of 0) are an error,
   as the schema of the standard has it.
2. Tensors on a GPU come through the memory of the machine, and no machine with a GPU has run this. For JAX, two devices
   of the CPU stand for others in the tests.
3. io-harness asks it about public files, damaged ones and servers. One question stays refused: a server that sends the
   whole file when it is asked for a part.
4. A new commit of bolide has to be taken by all libraries that stand on it at the same time. bolide's own `HANDOFF.md`
   has the list.
