from collections.abc import Sequence
from types import EllipsisType
from typing import Any, Literal, SupportsIndex

Library = Literal["torch", "jax", "numpy"] | None
Pick = SupportsIndex | slice | EllipsisType | Sequence[int] | Sequence[bool] | Any
Index = Pick | tuple[Pick, ...]

class Array:
    """Numbers that belong to no library. PyTorch, JAX and NumPy can take them over without a copy."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def address(self) -> int: ...
    def __dlpack__(self, **options: Any) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

class Dataset:
    """An array in a file. An index such as `array[100:200, 50]` reads that part of it."""

    @property
    def path(self) -> str: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> str | dict[str, Any]:
        """The name of the type, "str" for texts, or a dict with the types of the fields of records."""
    @property
    def compression(self) -> str | None: ...
    @property
    def mask(self) -> Any:
        """A number that stands for "no value", a `Dataset` which is true there, or None. It is not applied."""
    def read(self, index: Index | None = None, *, library: Library = None, device: Any = None) -> Any:
        """Read a part for another library, or to another device, than the file has."""
    def crops(self, starts: Any, size: Sequence[int], *, library: Library = None, device: Any = None) -> Any:
        """Many boxes of the same size as one tensor with a new first axis. `starts` has a row for each."""
    def __getitem__(self, key: Index) -> Any: ...
    def __len__(self) -> int: ...

class File:
    """An ASDF file."""

    @property
    def tree(self) -> Any:
        """Everything that the file says, as dicts and lists, where each array is a `Dataset`."""
    def keys(self) -> list[str]: ...
    def tag(self, path: str) -> str | None: ...
    def arrays(self) -> dict[str, Dataset]: ...
    def read(
        self, paths: Sequence[str], index: Index | None = None, *, library: Library = None, device: Any = None
    ) -> dict[str, Any]:
        """The same part of several arrays at once."""
    def crops(
        self, paths: Sequence[str], starts: Any, size: Sequence[int], *, library: Library = None, device: Any = None
    ) -> dict[str, Any]:
        """The same boxes of several arrays at once."""
    def check(self) -> list[int]:
        """The numbers of the blocks whose bytes do not have their checksum any more."""
    def __getitem__(self, path: str) -> Any: ...
    def __contains__(self, path: str) -> bool: ...

def open(source: Any, library: Library = "torch", device: Any = None) -> File: ...
def keep_unpacked(bytes: int) -> None: ...
