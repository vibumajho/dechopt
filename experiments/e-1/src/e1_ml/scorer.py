"""Exact-size scoring through the ``e-1 --ml-score`` CLI contract.

``RustScorer`` shells out to ``e-1 --ml-score <INPUT> <OUTPUT>``: it writes
one MLA1 batch atomically, runs the binary once, and parses the MLS1
response. ``FakeScorer`` implements the same I/O contract in-process for
unit tests and for dry runs when the Rust CLI is not built yet; its sizes
are a deterministic proxy-derived heuristic, NOT exact encoder sizes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mlformat import (
    AtlasBatch,
    FormatError,
    ScoreResponse,
    write_request,
    write_response,
)
from .proxy import proxy_scores

SUBPROCESS_TIMEOUT_S = 600


@dataclass(frozen=True)
class ScoreBatch:
    """One scoring round result. ``exact`` is False when produced by the
    fake scorer (proxy-derived sizes, never claim a win from these)."""

    floor_size: int
    sizes: np.ndarray  # int64 (n,)
    exact: bool
    source: str  # binary path, "fake", or test harness name


class Scorer:
    """Common interface: score one batch of same-dimension grids."""

    def score(self, rows: np.ndarray, width: int, height: int) -> ScoreBatch:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


class RustScorer(Scorer):
    """The real ``e-1 --ml-score`` CLI (or a stand-in command with the same
    argv contract, used by tests)."""

    def __init__(self, binary: str | os.PathLike[str] | list[str]) -> None:
        self.cmd: list[str] = (
            [str(binary)] if isinstance(binary, (str, os.PathLike)) else list(binary)
        )

    @property
    def name(self) -> str:
        return " ".join(self.cmd)

    def score(self, rows: np.ndarray, width: int, height: int) -> ScoreBatch:
        rows = np.atleast_2d(np.asarray(rows, dtype=np.uint64))
        batch = AtlasBatch(width=width, height=height, rows=rows)
        request = batch.to_bytes()
        with tempfile.TemporaryDirectory(prefix="e1-ml-score-") as tmp:
            inp = Path(tmp) / "in.bin"
            outp = Path(tmp) / "out.bin"
            inp.write_bytes(request)
            try:
                completed = subprocess.run(
                    [*self.cmd, "--ml-score", str(inp), str(outp)],
                    capture_output=True,
                    text=True,
                    timeout=SUBPROCESS_TIMEOUT_S,
                    check=False,
                )
            except OSError as e:
                raise RuntimeError(f"cannot run {self.cmd[0]}: {e}") from e
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{' '.join(self.cmd)} --ml-score failed (rc={completed.returncode}): "
                    f"{completed.stderr.strip() or completed.stdout.strip()}"
                )
            if not outp.exists():
                raise RuntimeError(f"{self.cmd[0]} wrote no output file")
            response = ScoreResponse.from_bytes(outp.read_bytes())
        if len(response) != len(batch):
            raise FormatError(
                f"scorer returned {len(response)} sizes for {len(batch)} inputs"
            )
        return ScoreBatch(
            floor_size=response.floor_size,
            sizes=np.array(response.sizes, dtype=np.int64),
            exact=True,
            source=self.name,
        )

    @classmethod
    def discover(cls, extra: str | os.PathLike[str] | None = None) -> "RustScorer | None":
        """Probe common build locations (and $E1_BIN) for a working CLI."""
        candidates: list[Path] = []
        if os.environ.get("E1_BIN"):
            candidates.append(Path(os.environ["E1_BIN"]))
        if extra:
            candidates.append(Path(extra))
        repo = Path(__file__).resolve().parents[4]
        candidates += [
            repo / "target" / "release" / "e-1",
            repo / "target" / "debug" / "e-1",
            repo / "experiments" / "e-1" / "target" / "release" / "e-1",
            repo / "experiments" / "e-1" / "target" / "debug" / "e-1",
        ]
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.X_OK) and probe_binary(cand):
                return cls(cand)
        return None


def probe_binary(binary: str | os.PathLike[str]) -> bool:
    """True when the binary answers one tiny batch with a valid MLS1."""
    try:
        rows = np.array([[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]], dtype=np.uint64)
        RustScorer(binary).score(rows, width=64, height=8)
        return True
    except (RuntimeError, FormatError, OSError, subprocess.SubprocessError):
        return False


class FakeScorer(Scorer):
    """Faithful to the *contract* (MLA1/MLS1 framing, counts, order,
    determinism, atomic files), but its sizes are a deterministic monotone
    transform of the corrected proxy — they are not exact encoder sizes and
    must never be reported as exact results."""

    def __init__(self, glyph_rows: np.ndarray, *, floor_size: int = 39_779) -> None:
        from .blobfont import byte_demand_table

        self.demand = byte_demand_table(glyph_rows)
        self.floor_size = floor_size
        self.exercise_files = True  # exercise the real file contract in tests

    @property
    def name(self) -> str:
        return "fake"

    def score(self, rows: np.ndarray, width: int, height: int) -> ScoreBatch:
        rows = np.atleast_2d(np.asarray(rows, dtype=np.uint64))
        batch = AtlasBatch(width=width, height=height, rows=rows)
        proxy = proxy_scores(batch.rows, width, self.demand)
        # Deterministic heuristic: exact-ish sizes live below the floor and
        # shrink as the proxy improves. Only ever a stand-in.
        gains = np.clip(6000 + proxy // 16, 0, self.floor_size - 35_000)
        sizes = (self.floor_size - gains).astype(np.int64)
        response = ScoreResponse(
            floor_size=self.floor_size, sizes=tuple(int(s) for s in sizes)
        )
        if self.exercise_files:
            with tempfile.TemporaryDirectory(prefix="e1-fake-score-") as tmp:
                inp, outp = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
                write_request(inp, batch)
                if AtlasBatch.from_bytes(inp.read_bytes()) != batch:
                    raise FormatError("fake scorer re-read mismatch")
                write_response(outp, response)
                if ScoreResponse.from_bytes(outp.read_bytes()) != response:
                    raise FormatError("fake scorer response re-read mismatch")
        return ScoreBatch(
            floor_size=response.floor_size, sizes=sizes, exact=False, source="fake"
        )


class FakeCliScript:
    """A tiny fake ``--ml-score`` CLI used by unit tests to exercise the
    RustScorer subprocess plumbing without the real Rust binary."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.path = Path(directory) / "fake-e-1.py"
        self.path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, r'%s')\n"
            "from e1_ml.mlformat import AtlasBatch, ScoreResponse, write_response\n"
            "batch = AtlasBatch.from_bytes(Path(sys.argv[2]).read_bytes())\n"
            "floor = 40000 - batch.width - batch.height\n"
            "sizes = tuple(1000 + i for i in range(len(batch)))\n"
            "write_response(sys.argv[3], ScoreResponse(floor_size=floor, sizes=sizes))\n"
            % Path(__file__).resolve().parents[1]
        )
        self.path.chmod(0o755)

    def scorer(self) -> RustScorer:
        return RustScorer([sys.executable, str(self.path)])
