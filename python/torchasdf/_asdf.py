"""Objects that only the library asdf and its extensions know, such as those of Astropy."""

import io
import sys


def knows(kind):
    """Whether it has a converter for this class. If nobody has imported it, nobody has such an object."""
    asdf = sys.modules.get("asdf")
    return asdf is not None and asdf.AsdfFile().extension_manager.handles_type(kind)


def dump(objects, is_old):
    """A file with a list of them under "objects". Tags of objects differ if it `is_old`."""
    names = ", ".join(sorted({f"{type(value).__module__}.{type(value).__qualname__}" for value in objects}))
    try:
        import asdf
    except ImportError:
        raise TypeError(f"ASDF has no type for {names}. The library asdf may know more, if you install it") from None
    file = io.BytesIO()
    try:
        asdf.AsdfFile({"objects": objects}, version="1.5.0" if is_old else "1.6.0").write_to(
            file, all_array_storage="internal"
        )
    except Exception as error:
        text = f"neither ASDF nor the installed extensions of the library asdf have a type for {names}: {error}"
        raise TypeError(text) from error
    return file.getvalue()


def load(data):
    """What the library asdf makes of the item "object" in this file."""
    try:
        import asdf
    except ImportError:
        raise ImportError("to make objects of what is in a file, install asdf, and asdf-astropy for Astropy") from None
    with asdf.open(io.BytesIO(data), lazy_load=False) as file:
        return file["object"]
