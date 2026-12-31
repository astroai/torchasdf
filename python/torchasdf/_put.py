"""New files that are on no disk of this machine."""

import os


def put(target, parts, overwrite):
    """Write each of `parts`, which has a name and bytes, beside `target`, and the one without a name to it."""
    if hasattr(target, "write"):
        for name, data in parts:
            if name is not None:
                raise ValueError("an open file has no other files beside it. Give the path, or no `external`")
            target.write(data)
        return
    import fsspec

    system, path = fsspec.core.url_to_fs(os.fspath(target))
    folder = path.rpartition("/")[0]
    places = [(path if name is None else f"{folder}/{name}", data) for name, data in parts]
    for place, _ in places:
        if not overwrite and system.exists(place):
            raise FileExistsError(f"{system.unstrip_protocol(place)} is there already. overwrite=True replaces it")
    for place, data in places:
        with system.open(place, "wb") as file:
            file.write(data)
