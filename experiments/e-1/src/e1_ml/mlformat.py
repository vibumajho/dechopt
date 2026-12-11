"""Strict binary codecs for the ``e-1 --ml-score`` scoring contract.

Input  (``MLA1``): magic b"MLA1" | u32 LE version=1 | u16 LE width |
u16 LE height | u32 LE count | count*height little-endian u64 rows.
Row bit ``x`` is ``1 << x`` (column 0 = least significant bit), matching
``TrainedAtlas`` in the Rust crate; every batch row shares the same dims.

Output (``MLS1``): magic b"MLS1" | u32 LE version=1 | u32 LE floor_size |
u32 LE count | count u32 LE raw exact candidate sizes in input order.
"""

from __future__ import annotations

import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MLA_MAGIC = b"MLA1"
MLS_MAGIC = b"MLS1"
PROTOCOL_VERSION = 1

#: ``TrainedAtlas`` accepts 1..=64 pixels per axis and rejects any row bit at
#: or beyond ``width``.
MIN_DIM = 1
MAX_DIM = 64

_HEADER = struct.Struct("<4sIHHI")
_FLOOR_HEADER = struct.Struct("<4sIII")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")


class FormatError(ValueError):
    """Raised for any structurally invalid request/response byte stream."""


def _check_dims(width: int, height: int) -> None:
    for name, value in (("width", width), ("height", height)):
        if not MIN_DIM <= value <= MAX_DIM:
            raise FormatError(
                f"{name} {value} out of range {MIN_DIM}..={MAX_DIM}"
            )


def _row_mask(width: int) -> np.ndarray:
    if width >= 64:
        return np.array(~np.uint64(0), dtype=np.uint64)
    return np.uint64((1 << width) - 1)


@dataclass(frozen=True)
class AtlasBatch:
    """A batch of candidate atlas states, one ``height``-row ``width``-wide
    grid per candidate. ``rows`` is an ``(count, height)`` uint64 array in
    LSB-first packing (bit ``x`` = column ``x``)."""

    width: int
    height: int
    rows: np.ndarray

    def __post_init__(self) -> None:
        _check_dims(self.width, self.height)
        if self.rows.dtype != np.uint64:
            raise FormatError("rows must be a uint64 array")
        if self.rows.ndim != 2 or self.rows.shape[1] != self.height:
            raise FormatError(
                f"rows must have shape (count, {self.height}), got {self.rows.shape}"
            )
        if (self.rows & ~_row_mask(self.width)).any():
            raise FormatError(f"a row has bits beyond atlas width {self.width}")

    def __len__(self) -> int:
        return int(self.rows.shape[0])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtlasBatch):
            return NotImplemented
        return (
            self.width == other.width
            and self.height == other.height
            and self.rows.shape == other.rows.shape
            and bool(np.array_equal(self.rows, other.rows))
        )

    def to_bytes(self) -> bytes:
        """Canonical little-endian byte serialization."""
        payload = np.ascontiguousarray(self.rows, dtype="<u8").tobytes()
        return _HEADER.pack(
            MLA_MAGIC, PROTOCOL_VERSION, self.width, self.height, len(self)
        ) + payload

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> "AtlasBatch":
        buf = bytes(data)
        if len(buf) < _HEADER.size:
            raise FormatError("truncated: shorter than the MLA1 header")
        magic, version, width, height, count = _HEADER.unpack_from(buf)
        if magic != MLA_MAGIC:
            raise FormatError(f"bad magic {magic!r}, expected {MLA_MAGIC!r}")
        if version != PROTOCOL_VERSION:
            raise FormatError(f"unsupported version {version}")
        _check_dims(width, height)
        body = _HEADER.size + count * height * _U64.size
        if len(buf) != body:
            raise FormatError(
                f"length mismatch: header declares {count}x{height} u64 rows, "
                f"stream is {len(buf)} bytes (expected {body})"
            )
        rows = np.frombuffer(
            buf, dtype="<u8", count=count * height, offset=_HEADER.size
        ).astype(np.uint64, copy=True).reshape(count, height)
        return cls(width=width, height=height, rows=rows)


@dataclass(frozen=True)
class ScoreResponse:
    """Exact sizes returned by the scorer. ``sizes[i]`` is the raw
    ``encode_atlas_candidate`` size of input candidate ``i`` (no floor
    clamp); ``floor_size`` is the once-per-run no-atlas floor."""

    floor_size: int
    sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if not 0 <= self.floor_size <= 0xFFFFFFFF:
            raise FormatError(f"floor_size {self.floor_size} out of u32 range")
        for i, size in enumerate(self.sizes):
            if not 0 <= size <= 0xFFFFFFFF:
                raise FormatError(f"size[{i}] {size} out of u32 range")

    def __len__(self) -> int:
        return len(self.sizes)

    def to_bytes(self) -> bytes:
        out = bytearray(_FLOOR_HEADER.pack(MLS_MAGIC, PROTOCOL_VERSION,
                                           self.floor_size, len(self.sizes)))
        for size in self.sizes:
            out += _U32.pack(size)
        return bytes(out)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> "ScoreResponse":
        buf = bytes(data)
        if len(buf) < _FLOOR_HEADER.size:
            raise FormatError("truncated: shorter than the MLS1 header")
        magic, version, floor_size, count = _FLOOR_HEADER.unpack_from(buf)
        if magic != MLS_MAGIC:
            raise FormatError(f"bad magic {magic!r}, expected {MLS_MAGIC!r}")
        if version != PROTOCOL_VERSION:
            raise FormatError(f"unsupported version {version}")
        expected = _FLOOR_HEADER.size + count * _U32.size
        if len(buf) != expected:
            raise FormatError(
                f"length mismatch: header declares {count} sizes, stream is "
                f"{len(buf)} bytes (expected {expected})"
            )
        sizes = tuple(
            _U32.unpack_from(buf, _FLOOR_HEADER.size + i * _U32.size)[0]
            for i in range(count)
        )
        return cls(floor_size=floor_size, sizes=sizes)


def write_atomic(path: str | os.PathLike[str], data: bytes) -> None:
    """Write ``data`` to ``path`` atomically: temp file in the same
    directory, flushed and fsynced, then ``os.replace`` (rename is atomic on
    POSIX). The temp file is removed on any failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    dir_fd = os.open(str(target.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def write_request(path: str | os.PathLike[str], batch: AtlasBatch) -> None:
    """Canonical-serialize, write atomically, re-read and validate. Refuses
    to leave a file whose bytes do not re-parse to the same batch."""
    data = batch.to_bytes()
    write_atomic(path, data)
    reread = AtlasBatch.from_bytes(Path(path).read_bytes())
    if reread != batch or reread.to_bytes() != data:
        raise FormatError(f"{path}: re-read validation failed")


def write_response(path: str | os.PathLike[str], response: ScoreResponse) -> None:
    """Same canonical-atomic-revalidate contract as :func:`write_request`."""
    data = response.to_bytes()
    write_atomic(path, data)
    reread = ScoreResponse.from_bytes(Path(path).read_bytes())
    if reread != response or reread.to_bytes() != data:
        raise FormatError(f"{path}: re-read validation failed")
