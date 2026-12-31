# Handoff: torchasdf

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads
and writes, what it promises, and how to build and test it.

- **What it is.** Arrays of ASDF files, such as the images of the Roman Space Telescope, and of FITS files with ASDF in
  them, such as those of Webb, into tensors and back, in Rust, without the library asdf and NumPy. It stands on
  [bolide](https://github.com/astroai/bolide) at `952abc6b`.
- **State.** Its tests pass on Linux with x86-64 and ARM, on macOS and on Windows. All arrays of these real files equal
  those of asdf and stdatamodels, bit by bit: an image, a mosaic and a segmentation of Roman, 58 files of Webb, of
  22 kinds, and 198 reference files of both. Random files are the same whether asdf or torchasdf has written them, and
  whichever reads them. It is not on PyPI.

## Decisions

- Version 1.6.0 of the standard, unless something in the tree has a tag that the library asdf knows only in 1.5.0.
- No schemas. The library asdf has them, and `file.object` and roman_datamodels go through it.
- Objects of Astropy also go through the library asdf, both ways, so their tags and versions are never ours to follow.
- A copy keeps blocks packed, with their checksums. Only another `compression` unpacks them.
- `src/fits.rs` goes through the HDUs of a FITS file itself, and does not use torchfits. An array that a tree names there
  is always a plain image or table, and so it can be one like all others here: with crops, records, servers and copies.
  The crate of torchfits 2.0 reads only paths and bytes, and is not released. What it alone can read is an error that
  names it.
- The type and shape of such an array are those of the HDU. The tree says them too, and stdatamodels ignores that.
- A tree is a graph. Whoever goes through one stops at a list or a map that they are in already, see `DEEPEST` in
  `src/tree.rs`.
- YAML is what PyYAML reads, and not what its rules say. `src/mend.rs` puts spaces in front of lines that are not far
  enough to the right within brackets and quotes, and only once the parser has refused the text.

## What real files have found

Files of the archives have what no test has thought of, so new kinds of them are worth more than new random ones.

| | |
| --- | --- |
| Webb, `nrs1_s2d.fits` | transforms that are the inverse of their inverse, so trees that lead back to themselves |
| Webb, `nrs1_s2d.fits` | 466 HDUs, each of which was a request to a server |
| Webb, `nrs1_calints.fits` | many small cubes of a large one took longer than with Astropy, until they were read together |
| CRDS, `jwst_miri_abvegaoffset_0002.asdf` | a list in brackets that goes on in the next line without more spaces |
| CRDS, NIRSpec `chromcorr` | arrays with two names |
| Zenodo 23006149 | `!!omap`, from Astropy's tables |

Webb's files are at `https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/`, and the reference files of both
telescopes at `https://jwst-crds.stsci.edu/unchecked_get/references/jwst/` and
`https://roman-crds.stsci.edu/unchecked_get/references/roman/`. `stdatamodels.asdf_in_fits.open` and `asdf.open` say what
is right. asdf fills in what its schemas have as a default, which torchasdf does not: that is no fault.

## Open

1. Nothing writes ASDF within FITS. Whether anybody needs it is not decided. Arrays that repeat the same bytes (strides
   of 0) are an error, as the schema of the standard has it.
2. Tensors on a GPU come through the memory of the machine, and no machine with a GPU has run this. For JAX, two devices
   of the CPU stand for others in the tests.
3. io-harness asks it about public files, damaged ones and servers. One question stays refused: a server that sends the
   whole file when it is asked for a part.
4. On Windows, no file stays open from one request to the next, so each of them reads the tree again, and unpacks a block
   of zlib again. bolide's `HANDOFF.md` has an idea for it.
5. A new commit of bolide has to be taken by all libraries that stand on it at the same time. bolide's own `HANDOFF.md`
   has the list.
