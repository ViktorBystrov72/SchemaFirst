"""Publish complete files or a verified fit on the same local filesystem."""

from pathlib import Path
import os
from tempfile import TemporaryDirectory


def write_text(path, data):
    """Create the destination once, even if the writer stops during write_text."""
    path = Path(path)
    with TemporaryDirectory(dir=path.parent, prefix=".pending-") as work:
        staged = Path(work) / path.name
        staged.write_text(data, encoding="utf-8")
        # A hard link fails if a previous result is already present.
        os.link(staged, path)


def publish_fit(folder, bundle, writer, verify):
    """One series process owns the run. Never expose a partly written fit."""
    folder = Path(folder)
    folder.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".pending-") as work:
        staged = Path(work) / folder.name
        writer(staged, bundle)
        verify(staged, bundle)
        if os.path.lexists(folder):
            raise FileExistsError(folder)
        staged.rename(folder)
