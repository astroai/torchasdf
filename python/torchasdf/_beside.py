"""Where a file is that another one names."""

import os
import posixpath
from urllib.parse import unquote, urljoin, urlsplit


class Place:
    """A file in a file system of fsspec, which `open` takes."""

    def __init__(self, fs, path):
        self.fs, self.path = fs, path

    def __repr__(self):
        return repr(self.fs.unstrip_protocol(self.path))


def beside(source, name):
    """What `open` takes for `name`, which stands in the file `source`.

    Whoever has written a file on a server must not choose files on this machine, so `source` leads to one here only if
    it is one itself. Any file can name addresses of the web, as in the library asdf.
    """
    name = name.partition("#")[0]
    if name.lower().startswith(("http://", "https://")):
        return name
    system, path = getattr(source, "fs", None), getattr(source, "path", None)
    if isinstance(source, str) and "://" in source:
        from fsspec.core import url_to_fs

        system, path = url_to_fs(source)
    if system is not None and isinstance(path, str) and not urlsplit(name).scheme:
        if path.startswith(("http://", "https://")):
            return Place(system, urljoin(path, name))
        return Place(system, posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(name))))
    # A file that somebody has opened on a disk knows its name.
    here = getattr(source, "name", None)
    if isinstance(here, str) and os.path.isfile(here) and not urlsplit(name).scheme:
        return os.path.join(os.path.dirname(os.path.abspath(here)), unquote(name))
    raise NotImplementedError(f"the file has something in {name}, and nobody knows where that is")
