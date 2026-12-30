# Handoff: torchasdf

State on 29 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads,
what it promises, and how to build and test it.

- **What it is.** Arrays of ASDF files, such as the images of the Roman Space Telescope, into tensors, in Rust, without the
  library asdf and NumPy. It does not write. It stands on [bolide](https://github.com/astroai/bolide) at `8983c4bd`.
- **State.** Its tests pass on Linux. All 181 arrays of an image, a mosaic and a segmentation of Roman equal those of asdf,
  bit by bit. It is private, and not on PyPI.

`export CARGO_NET_GIT_FETCH_WITH_CLI=true` lets cargo fetch bolide, which is private, with the login of git.

## Open

1. It does not read blocks in other files, ASDF within FITS (as from Webb), or arrays that repeat the same bytes. It says
   so in an error.
2. io-harness has no questions about it, and the wheels for the Mac, ARM and Windows have not run anywhere.
3. A new commit of bolide has to be taken by all libraries that stand on it at the same time. bolide's own `HANDOFF.md`
   has the list.
