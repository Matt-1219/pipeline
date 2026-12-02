"""Durable artifact writes preceding authoritative database state changes."""

import json
import os
import uuid
from pathlib import Path


def atomic_json(path: Path, value, fault=lambda _: None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x") as file:
        json.dump(value, file, indent=2)
        file.flush()
        os.fsync(file.fileno())
    fault("before_rename")
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
