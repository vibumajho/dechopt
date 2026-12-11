"""raw.bin parsing (count/FNV verification) and font feature tests."""

from pathlib import Path

import numpy as np
import pytest

from e1_ml.blobfont import (
    BlobError,
    byte_demand_table,
    font_features,
    fnv1a32,
    load_raw_blob,
)

REPO = Path(__file__).resolve().parents[3]
RAW_BIN = REPO / "target" / "e-1" / "raw.bin"

REAL_FONT = RAW_BIN.exists()


@pytest.mark.skipif(not REAL_FONT, reason="target/e-1/raw.bin not built yet")
class TestRealRawBin:
    def test_parses_with_fnv_and_count(self):
        font = load_raw_blob(RAW_BIN)
        # 55642 bytes = 10 header + 4 count + 6953*8 glyph bytes + 4 checksum
        assert font.count == 6953
        assert font.glyph_rows.shape == (6953, 8)
        assert font.glyph_rows.dtype == np.uint8
        # FNV-1a over the payload matches the stored trailer
        data = RAW_BIN.read_bytes()
        assert font.fnv == fnv1a32(data[10:-4])

    def test_glyph_matrices_shape_and_values(self):
        font = load_raw_blob(RAW_BIN)
        mats = font.matrices()
        assert mats.shape == (6953, 8, 8)
        assert mats.dtype == np.bool_
        # MSB-left: the highest bit of row byte 0 is pixel (0, 0)
        first = font.glyph_rows[0]
        assert mats[0, 0, 0] == bool(first[0] >> 7 & 1)
        assert mats[0, 0, 7] == bool(first[0] & 1)

    def test_font_features_shape_and_determinism(self):
        font = load_raw_blob(RAW_BIN)
        f1 = font_features(font.glyph_rows)
        f2 = font_features(font.glyph_rows)
        assert f1.shape == (272,)
        assert f1.dtype == np.float32
        assert np.array_equal(f1, f2)
        assert np.isfinite(f1).all()
        # demand histogram slice is normalized to [0, 1]
        assert (f1[:256] >= 0).all() and (f1[:256] <= 1.0).all()


class TestFnv1a32:
    def test_published_vectors(self):
        assert fnv1a32(b"") == 0x811C_9DC5
        assert fnv1a32(b"a") == 0xE40C_292C
        assert fnv1a32(b"foobar") == 0xBF9C_F968


class TestBlobRefusals:
    def make_blob(self, count=2):
        payload = count.to_bytes(4, "little") + bytes(range(8 * count))
        return (
            b"E1GF"
            + bytes([0, 1])
            + len(payload).to_bytes(4, "little")
            + payload
            + fnv1a32(payload).to_bytes(4, "little")
        )

    def test_synthetic_roundtrip(self, tmp_path: Path):
        data = self.make_blob(count=3)
        p = tmp_path / "ok.bin"
        p.write_bytes(data)
        font = load_raw_blob(p)
        assert font.count == 3
        assert font.glyph_rows.shape == (3, 8)
        assert font.glyph_rows[2].tolist() == list(range(16, 24))

    def test_refuses_truncation(self, tmp_path: Path):
        data = self.make_blob()
        for n in range(len(data)):
            p = tmp_path / "t.bin"
            p.write_bytes(data[:n])
            with pytest.raises(BlobError):
                load_raw_blob(p)

    def test_refuses_corrupt_payload(self, tmp_path: Path):
        data = bytearray(self.make_blob())
        data[15] ^= 0x55
        p = tmp_path / "c.bin"
        p.write_bytes(bytes(data))
        with pytest.raises(BlobError, match="FNV"):
            load_raw_blob(p)

    def test_refuses_bad_magic(self, tmp_path: Path):
        data = bytearray(self.make_blob())
        data[0:4] = b"XXXX"
        p = tmp_path / "m.bin"
        p.write_bytes(bytes(data))
        with pytest.raises(BlobError, match="magic"):
            load_raw_blob(p)

    def test_refuses_wrong_format_id(self, tmp_path: Path):
        data = bytearray(self.make_blob())
        data[4] = 1
        p = tmp_path / "i.bin"
        p.write_bytes(bytes(data))
        with pytest.raises(BlobError, match="not raw"):
            load_raw_blob(p)

    def test_refuses_bad_version(self, tmp_path: Path):
        data = bytearray(self.make_blob())
        data[5] = 9
        p = tmp_path / "v.bin"
        p.write_bytes(bytes(data))
        with pytest.raises(BlobError, match="version"):
            load_raw_blob(p)

    def test_refuses_count_length_mismatch(self, tmp_path: Path):
        data = bytearray(self.make_blob())
        data[10:14] = (99).to_bytes(4, "little")  # count inside the payload
        # recompute a *valid* checksum so the FNV guard passes and the
        # count/payload consistency check is what refuses the file
        payload = bytes(data[10:-4])
        data[-4:] = fnv1a32(payload).to_bytes(4, "little")
        p = tmp_path / "n.bin"
        p.write_bytes(bytes(data))
        with pytest.raises(BlobError, match="implies"):
            load_raw_blob(p)


def synthetic_glyphs(n=12):
    rng = np.random.default_rng(3)
    return rng.integers(0, 256, size=(n, 8)).astype(np.uint8)


class TestByteDemand:
    def test_cap_and_zero_byte(self):
        g = np.zeros((300, 8), np.uint8)
        g[:, 0] = 0x18  # 300 occurrences of byte 0x18, above the cap of 15
        d = byte_demand_table(g)
        assert d[0x18] == 15
        assert d[0] == 0  # blank rows never create demand
        g2 = np.full((1, 8), 0x7E, np.uint8)
        assert byte_demand_table(g2)[0x7E] == 8  # below the cap
