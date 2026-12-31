"""What `torchasdf` returns besides tensors and the usual types of Python."""

from typing import Any, NamedTuple


class Masked(NamedTuple):
    """Numbers, and which of them have no value: a tensor of the same shape that is true there."""

    values: Any
    mask: Any


class TaggedDict(dict):
    """A dict, with what the file calls this kind of thing in `tag`, such as "tag:stsci.edu:asdf/time/time-1.4.0"."""

    def __init__(self, value=(), tag=None):
        super().__init__(value)
        self.tag = tag


class TaggedList(list):
    """A list with a `tag`, see `TaggedDict`."""

    def __init__(self, value=(), tag=None):
        super().__init__(value)
        self.tag = tag


class TaggedStr(str):
    """A text with a `tag`, see `TaggedDict`."""

    def __new__(cls, value="", tag=None):
        made = super().__new__(cls, value)
        made.tag = tag
        return made
