"""Strict reader/writer tests for the MLA1/MLS1 scoring contract."""

from pathlib import Path

import numpy as np
import pytest

from e1_ml.mlformat import (
    MAX_DIM,
    AtlasBatch,
    FormatError,
    ScoreResponse,
    write_request,
    write_response,
)


def batch(count=3, width=16, height=8, seed=7):
    rng = np.random.default_rng(seed)
    mask = (1 << width) - 1
    rows = (rng.integers(0, 1 << 32, size=(count, height)) & mask).astype(np.uint64)
    return AtlasBatch(width=width, height=height, rows=rows)


class TestAtlasBatch:
    def test_roundtrip_canonical_bytes(self):
        b = batch()
        data = b.to_bytes()
        assert data[:4] == b"MLA1"
        assert AtlasBatch.from_bytes(data) == b
        assert AtlasBatch.from_bytes(data).to_bytes() == data  # canonical

    def test_header_layout(self):
        b = batch(count=2, width=16, height=8)
        data = b.to_bytes()
        assert len(data) == 16 + 2 * 8 * 8
        assert data[4:8] == (1).to_bytes(4, "little")  # version u32=1
        assert data[8:10] == (16).to_bytes(2, "little")
        assert data[10:12] == (8).to_bytes(2, "little")
        assert data[12:16] == (2).to_bytes(4, "little")

    def test_row_bit_order_lsb(self):
        rows = np.array([[1], [0], [0]], dtype=np.uint64)  # grid 0: bit 0 set
        b = AtlasBatch(width=8, height=1, rows=rows)
        data = b.to_bytes()
        assert data[16:24] == (1).to_bytes(8, "little")  # first grid's row

    def test_bits_beyond_width_rejected(self):
        rows = np.array([[1 << 8]], dtype=np.uint64)
        with pytest.raises(FormatError, match="beyond atlas width"):
            AtlasBatch(width=8, height=1, rows=rows)

    def test_dims_out_of_range(self):
        rows = np.zeros((1, 1), np.uint64)
        with pytest.raises(FormatError, match="width"):
            AtlasBatch(width=0, height=1, rows=rows)
        with pytest.raises(FormatError, match="height"):
            AtlasBatch(width=8, height=MAX_DIM + 1, rows=np.zeros((1, 65), np.uint64))

    def test_shape_mismatch_rejected(self):
        with pytest.raises(FormatError, match="shape"):
            AtlasBatch(width=8, height=4, rows=np.zeros((1, 5), np.uint64))
        with pytest.raises(FormatError, match="uint64"):
            AtlasBatch(width=8, height=1, rows=np.zeros((1, 1), np.int64))


class TestParseRefusals:
    def test_refuses_truncation_at_every_prefix(self):
        data = batch().to_bytes()
        for n in range(len(data)):
            with pytest.raises(FormatError):
                AtlasBatch.from_bytes(data[:n])

    def test_refuses_extra_trailing_bytes(self):
        data = batch().to_bytes() + b"\x00"
        with pytest.raises(FormatError, match="length mismatch"):
            AtlasBatch.from_bytes(data)

    def test_refuses_bad_magic(self):
        data = bytearray(batch().to_bytes())
        data[0:4] = b"MLA0"
        with pytest.raises(FormatError, match="magic"):
            AtlasBatch.from_bytes(bytes(data))

    def test_refuses_bad_version(self):
        data = bytearray(batch().to_bytes())
        data[4:8] = (2).to_bytes(4, "little")
        with pytest.raises(FormatError, match="version"):
            AtlasBatch.from_bytes(bytes(data))

    def test_refuses_count_too_large(self):
        data = bytearray(batch(count=1).to_bytes())
        data[12:16] = (2).to_bytes(4, "little")
        with pytest.raises(FormatError, match="length mismatch"):
            AtlasBatch.from_bytes(bytes(data))

    def test_refuses_dims_over_64(self):
        data = bytearray(batch(width=8, height=8).to_bytes())
        data[8:10] = (65).to_bytes(2, "little")
        with pytest.raises(FormatError, match="out of range"):
            AtlasBatch.from_bytes(bytes(data))


class TestScoreResponse:
    def test_roundtrip(self):
        r = ScoreResponse(floor_size=39765, sizes=(39765, 1000, 1))
        data = r.to_bytes()
        assert data[:4] == b"MLS1"
        assert ScoreResponse.from_bytes(data) == r
        assert ScoreResponse.from_bytes(data).to_bytes() == data

    def test_refusals(self):
        good = ScoreResponse(floor_size=1, sizes=(1, 2)).to_bytes()
        for n in range(len(good)):
            with pytest.raises(FormatError):
                ScoreResponse.from_bytes(good[:n])
        too_many = bytearray(good)
        too_many[12:16] = (3).to_bytes(4, "little")
        with pytest.raises(FormatError):
            ScoreResponse.from_bytes(bytes(too_many))
        with pytest.raises(FormatError, match="floor_size"):
            ScoreResponse(floor_size=1 << 32, sizes=())
        bad_magic = bytearray(good)
        bad_magic[0:4] = b"XXXX"
        with pytest.raises(FormatError, match="magic"):
            ScoreResponse.from_bytes(bytes(bad_magic))


class TestAtomicWriteAndReread:
    def test_write_request_rereads_and_validates(self, tmp_path: Path):
        b = batch()
        p = tmp_path / "in.bin"
        write_request(p, b)
        assert AtlasBatch.from_bytes(p.read_bytes()) == b
        assert not list(tmp_path.glob("*.tmp"))  # no temp litter

    def test_write_response_rereads_and_validates(self, tmp_path: Path):
        r = ScoreResponse(floor_size=42, sizes=(42,))
        p = tmp_path / "out.bin"
        write_response(p, r)
        assert ScoreResponse.from_bytes(p.read_bytes()) == r

    def test_overwrite_is_atomic_replace(self, tmp_path: Path):
        p = tmp_path / "in.bin"
        write_request(p, batch(seed=1))
        write_request(p, batch(seed=2))
        assert AtlasBatch.from_bytes(p.read_bytes()) == batch(seed=2)
