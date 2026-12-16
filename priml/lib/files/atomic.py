"""Replace a file whole: a reader sees the old file or the new one, never part.

Typical usage example:

  write_atomically(path, write=lambda stream: stream.write(payload))
  write_atomically(checkpoint, write=partial(torch.save, state), durable=True)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import os
import uuid


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import BinaryIO


def write_atomically(
    path: Path,
    write: Callable[[BinaryIO], object],
    *,
    durable: bool = False,
) -> None:
    """Write ``path`` through a hidden sibling renamed into place.

    An interrupted write leaves the old file or none, never a partial one, and
    two processes writing one path never share a staging file. The sibling sits
    in ``path``'s directory, so the rename never crosses a filesystem, and the
    new file takes the mode the umask gives any new file.

    Args:
      path: Destination; its directory must exist.
      write: Writes the content to the open binary stream it is given.
      durable: Flush the file, then its directory, to the disk before returning,
        so the new file survives a power loss.

    """
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with staged.open("xb") as stream:
            write(stream)
            if durable:
                stream.flush()
                os.fsync(stream.fileno())
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    if durable:
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
