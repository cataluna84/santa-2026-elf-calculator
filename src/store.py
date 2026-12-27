"""Atomic best-program store with source tracking and verified submission export.

Directory layout (under --store-dir, default `store/`):
  store/best/<puzzle_id>.json     - Verified best program per puzzle with provenance
  store/provenance.jsonl          - Append-only audit log of every accepted update
  store/backups/                  - Timestamped backups of overwritten programs & snapshots
  store/.store.lock               - Advisory file lock for safe concurrent ingestion

Policies enforced strictly:
  1. Clean-room by default. A `public:` solver name explicitly identifies a public
     source. Sample and scraped inputs are forbidden under either policy.
  2. VERIFY BEFORE WRITE: Every candidate MUST pass src.verifier.verify_program().
  3. STRICT IMPROVEMENT: Updates only if strictly shorter (`new_len < old_len`), or
     on equal length if strictly lower peak live registers (`new_peak < old_peak`).
  4. ATOMIC WRITES: Temp file + flush + fsync + os.replace() under exclusive flock.
  5. VERIFIED EXPORT: export_submission() writes atomically to disk and runs full
     round-trip verification via verify_submission_csv() on the written CSV file.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from src.verifier import (
    Puzzle,
    SubmissionVerifyResult,
    VerifyResult,
    load_puzzles,
    serialize_program,
    verify_program,
    verify_submission_csv,
)

FORBIDDEN_SOURCE_TOKENS = ("sample_submission", "external", "kaggle_public", "scraped")
PUBLIC_SOLVER_PREFIX = "public:"


def _is_public_source(solver: str) -> bool:
    return solver.startswith(PUBLIC_SOLVER_PREFIX)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically to `path` using temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _program_sha256(canonical_json: str) -> str:
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


@dataclass
class IngestOutcome:
    puzzle_id: str
    accepted: bool
    reason: str
    old_length: int | None
    new_length: int | None
    old_peak_live_regs: int | None
    new_peak_live_regs: int | None


@dataclass
class BatchIngestSummary:
    total_candidates: int
    accepted: int
    improved_length: int
    improved_tiebreak_regs: int
    newly_added: int
    rejected_invalid: int
    rejected_not_better: int
    total_length_saved: int
    backup_file: str | None
    outcomes: list[IngestOutcome]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_candidates": self.total_candidates,
            "accepted": self.accepted,
            "improved_length": self.improved_length,
            "improved_tiebreak_regs": self.improved_tiebreak_regs,
            "newly_added": self.newly_added,
            "rejected_invalid": self.rejected_invalid,
            "rejected_not_better": self.rejected_not_better,
            "total_length_saved": self.total_length_saved,
            "backup_file": self.backup_file,
        }


class BestProgramStore:
    """Atomic best-program store backed by per-puzzle JSON files."""

    def __init__(
        self,
        store_dir: str | Path = "store",
        puzzles_csv: str | Path = "data/puzzles.csv",
        practice_csv: str | Path | None = "data/practice_puzzles.csv",
    ) -> None:
        self.store_dir = Path(store_dir)
        self.best_dir = self.store_dir / "best"
        self.backups_dir = self.store_dir / "backups"
        self.provenance_path = self.store_dir / "provenance.jsonl"
        self.lock_path = self.store_dir / ".store.lock"
        self.puzzles_csv = Path(puzzles_csv)
        self.practice_csv = Path(practice_csv) if practice_csv is not None else None

        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.best_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)

        self.scored_puzzles: dict[str, Puzzle] = load_puzzles(self.puzzles_csv)
        self.practice_puzzles: dict[str, Puzzle] = (
            load_puzzles(self.practice_csv)
            if (self.practice_csv is not None and self.practice_csv.exists())
            else {}
        )
        self.all_puzzles: dict[str, Puzzle] = {
            **self.scored_puzzles,
            **self.practice_puzzles,
        }

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def _entry_path(self, puzzle_id: str) -> Path:
        return self.best_dir / f"{puzzle_id}.json"

    def _validate_clean_room_source(self, solver: str, run_id: str, notes: str) -> None:
        combined = f"{solver} {run_id} {notes}".lower()
        tokens = FORBIDDEN_SOURCE_TOKENS
        if _is_public_source(solver):
            tokens = ("sample_submission", "scraped")
        for tok in tokens:
            if tok in combined:
                raise ValueError(
                    f"Clean-room policy violation: forbidden token {tok!r} in metadata "
                    f"(solver={solver!r}, run_id={run_id!r})"
                )

    def get(self, puzzle_id: str) -> dict[str, Any] | None:
        p = self._entry_path(puzzle_id)
        if not p.exists():
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_all(self, subset_ids: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if subset_ids is not None:
            for pid in subset_ids:
                entry = self.get(pid)
                if entry is not None:
                    out[pid] = entry
            return out
        for p in sorted(self.best_dir.glob("*.json")):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            pid = data.get("id", p.stem)
            out[pid] = data
        return out

    def _is_strictly_better(
        self, new_res: VerifyResult, existing: dict[str, Any] | None
    ) -> tuple[bool, str]:
        if existing is None:
            return True, "new"
        old_len = int(existing["length"])
        old_peak = int(existing["peak_live_regs"])
        if new_res.length < old_len:
            return True, "shorter"
        if new_res.length == old_len and new_res.peak_live_regs < old_peak:
            return True, "lower_peak_live_regs"
        return False, f"not_better (cand={new_res.length}/peak={new_res.peak_live_regs} vs best={old_len}/peak={old_peak})"

    def _build_record(
        self,
        puzzle_id: str,
        program: list[list[Any]],
        vres: VerifyResult,
        solver: str,
        run_id: str,
        notes: str,
        timestamp: str,
    ) -> dict[str, Any]:
        canonical = serialize_program(program)
        return {
            "id": puzzle_id,
            "program": program,
            "length": vres.length,
            "byte_length": len(canonical.encode("utf-8")),
            "peak_live_regs": vres.peak_live_regs,
            "distinct_regs_used": vres.distinct_regs_used,
            "regs_defined_total": vres.regs_defined_total,
            "max_reg_index": vres.max_reg_index,
            "max_value_seen": vres.max_value_seen,
            "max_value_ratio": round(vres.max_value_ratio, 6),
            "op_counts": dict(vres.op_counts),
            "dead_non_target_ops": vres.dead_non_target_ops,
            "solver": solver,
            "run_id": run_id,
            "notes": notes,
            "clean_room": not _is_public_source(solver),
            "public_source": _is_public_source(solver),
            "updated_at": timestamp,
            "program_sha256": _program_sha256(canonical),
        }

    def ingest_many(
        self,
        candidates: Mapping[str, Any],
        *,
        solver: str,
        run_id: str | None = None,
        notes: str = "",
    ) -> BatchIngestSummary:
        """Verify and atomically ingest a batch of candidate programs into the store."""
        actual_run_id = run_id or f"{solver}_{_utc_stamp()}"
        self._validate_clean_room_source(solver, actual_run_id, notes)

        outcomes: list[IngestOutcome] = []
        accepted = 0
        improved_length = 0
        improved_tiebreak = 0
        newly_added = 0
        rejected_invalid = 0
        rejected_not_better = 0
        total_saved = 0
        overwritten_backup: dict[str, dict[str, Any]] = {}
        prov_lines: list[str] = []
        backup_file: str | None = None

        with self._exclusive_lock():
            now_iso = _utc_now_iso()
            for pid, raw_prog in candidates.items():
                puzzle = self.all_puzzles.get(pid)
                if puzzle is None:
                    rejected_invalid += 1
                    outcomes.append(
                        IngestOutcome(pid, False, "unknown_puzzle_id", None, None, None, None)
                    )
                    continue

                if isinstance(raw_prog, str):
                    vres = verify_program(
                        puzzle, raw_prog, program_json=raw_prog, compute_diagnostics=True
                    )
                    prog_obj = json.loads(raw_prog) if vres.valid else None
                else:
                    vres = verify_program(puzzle, raw_prog, compute_diagnostics=True)
                    prog_obj = raw_prog if vres.valid else None

                if not vres.valid or prog_obj is None:
                    rejected_invalid += 1
                    outcomes.append(
                        IngestOutcome(
                            pid,
                            False,
                            f"invalid: {vres.error}",
                            None,
                            vres.length,
                            None,
                            None,
                        )
                    )
                    continue

                existing = self.get(pid)
                old_len = int(existing["length"]) if existing is not None else None
                old_peak = int(existing["peak_live_regs"]) if existing is not None else None
                better, reason = self._is_strictly_better(vres, existing)

                if not better:
                    rejected_not_better += 1
                    outcomes.append(
                        IngestOutcome(
                            pid,
                            False,
                            reason,
                            old_len,
                            vres.length,
                            old_peak,
                            vres.peak_live_regs,
                        )
                    )
                    continue

                if existing is not None:
                    overwritten_backup[pid] = existing

                new_rec = self._build_record(
                    pid, prog_obj, vres, solver, actual_run_id, notes, now_iso
                )
                _atomic_write_text(
                    self._entry_path(pid), json.dumps(new_rec, separators=(",", ":"))
                )

                accepted += 1
                if reason == "new":
                    newly_added += 1
                elif reason == "shorter":
                    improved_length += 1
                    assert old_len is not None
                    total_saved += old_len - vres.length
                else:
                    improved_tiebreak += 1

                prov_entry = {
                    "timestamp": now_iso,
                    "puzzle_id": pid,
                    "reason": reason,
                    "solver": solver,
                    "run_id": actual_run_id,
                    "old_length": old_len,
                    "new_length": vres.length,
                    "delta_length": (vres.length - old_len) if old_len is not None else None,
                    "old_peak_live_regs": old_peak,
                    "new_peak_live_regs": vres.peak_live_regs,
                    "byte_length": new_rec["byte_length"],
                    "program_sha256": new_rec["program_sha256"],
                    "notes": notes,
                }
                prov_lines.append(json.dumps(prov_entry, separators=(",", ":")))
                outcomes.append(
                    IngestOutcome(
                        pid,
                        True,
                        reason,
                        old_len,
                        vres.length,
                        old_peak,
                        vres.peak_live_regs,
                    )
                )

            if overwritten_backup:
                bpath = self.backups_dir / f"overwritten_{_utc_stamp()}_{actual_run_id}.json"
                _atomic_write_text(
                    bpath,
                    json.dumps(
                        {
                            "timestamp": now_iso,
                            "run_id": actual_run_id,
                            "solver": solver,
                            "replaced_count": len(overwritten_backup),
                            "programs": overwritten_backup,
                        },
                        separators=(",", ":"),
                    ),
                )
                backup_file = str(bpath)

            if prov_lines:
                with open(self.provenance_path, "a", encoding="utf-8") as pf:
                    pf.write("\n".join(prov_lines) + "\n")
                    pf.flush()
                    os.fsync(pf.fileno())

        return BatchIngestSummary(
            total_candidates=len(candidates),
            accepted=accepted,
            improved_length=improved_length,
            improved_tiebreak_regs=improved_tiebreak,
            newly_added=newly_added,
            rejected_invalid=rejected_invalid,
            rejected_not_better=rejected_not_better,
            total_length_saved=total_saved,
            backup_file=backup_file,
            outcomes=outcomes,
        )

    def ingest_one(
        self,
        puzzle_id: str,
        program: Any,
        *,
        solver: str,
        run_id: str | None = None,
        notes: str = "",
    ) -> IngestOutcome:
        summary = self.ingest_many(
            {puzzle_id: program}, solver=solver, run_id=run_id, notes=notes
        )
        return summary.outcomes[0]

    def create_backup(self, tag: str = "snapshot") -> Path:
        """Create a full timestamped backup snapshot of all best programs currently in the store."""
        with self._exclusive_lock():
            entries = self.load_all()
            bpath = self.backups_dir / f"snapshot_{_utc_stamp()}_{tag}.json"
            _atomic_write_text(
                bpath,
                json.dumps(
                    {
                        "timestamp": _utc_now_iso(),
                        "tag": tag,
                        "count": len(entries),
                        "programs": entries,
                    },
                    separators=(",", ":"),
                ),
            )
            return bpath

    def export_submission(
        self,
        out_csv: str | Path,
        *,
        require_all_scored: bool = True,
    ) -> SubmissionVerifyResult:
        """Export scored best programs to CSV atomically and verify round-trip from disk."""
        out_path = Path(out_csv)
        with self._exclusive_lock():
            scored_ids = list(self.scored_puzzles.keys())
            rows: list[tuple[str, str]] = []
            missing: list[str] = []
            for pid in scored_ids:
                entry = self.get(pid)
                if entry is None:
                    missing.append(pid)
                    continue
                rows.append((pid, serialize_program(entry["program"])))

            if require_all_scored and missing:
                raise RuntimeError(
                    f"Cannot export full submission: {len(missing)} scored puzzles missing "
                    f"from store (first few: {missing[:10]})"
                )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent)
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f, lineterminator="\n")
                    writer.writerow(["id", "program"])
                    for pid, prog_json in rows:
                        writer.writerow([pid, prog_json])
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, out_path)
            except BaseException:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

        # Full round-trip verification directly from disk via src/verifier.py
        vres = verify_submission_csv(
            out_path,
            self.puzzles_csv,
            require_all_ids=require_all_scored,
            compute_diagnostics=True,
        )
        if not vres.valid:
            raise RuntimeError(
                f"Exported submission {out_path} failed round-trip disk verification: "
                f"{vres.errors[:10]}"
            )
        return vres

    def status(self) -> dict[str, Any]:
        entries = self.load_all()
        scored_present = [entries[pid] for pid in self.scored_puzzles if pid in entries]
        practice_present = [entries[pid] for pid in self.practice_puzzles if pid in entries]
        scored_total = sum(int(e["length"]) for e in scored_present)
        practice_total = sum(int(e["length"]) for e in practice_present)
        scored_peak48 = sum(1 for e in scored_present if int(e["peak_live_regs"]) >= 48)
        return {
            "store_dir": str(self.store_dir),
            "scored_solved": len(scored_present),
            "scored_expected": len(self.scored_puzzles),
            "scored_complete": len(scored_present) == len(self.scored_puzzles),
            "scored_total_ops": scored_total,
            "scored_peak_live_at_48": scored_peak48,
            "practice_solved": len(practice_present),
            "practice_expected": len(self.practice_puzzles),
            "practice_total_ops": practice_total,
        }


def load_candidates_from_path(path: str | Path) -> dict[str, Any]:
    """Load candidate programs from a CSV, directory of JSONs, or single JSON mapping."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candidate path does not exist: {p}")

    # Refuse accidental ingestion of official sample_submission.csv
    if "sample_submission" in p.name.lower():
        raise ValueError(
            "Refusing to load sample_submission as a clean-room candidate! "
            "Use src/eval_bench.py for external baseline comparison only."
        )

    if p.is_dir():
        out: dict[str, Any] = {}
        for fp in sorted(p.glob("*.json")):
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "program" in data:
                pid = str(data.get("id", fp.stem))
                out[pid] = data["program"]
            elif isinstance(data, list):
                out[fp.stem] = data
            else:
                raise ValueError(f"Unrecognized JSON format in {fp}")
        return out

    if p.suffix.lower() == ".csv":
        prev_limit = csv.field_size_limit()
        csv.field_size_limit(max(prev_limit, 16 * 1024 * 1024))
        out = {}
        try:
            with open(p, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != ["id", "program"]:
                    raise ValueError(
                        f"Expected CSV header ['id', 'program'], got {reader.fieldnames!r}"
                    )
                for row in reader:
                    out[row["id"]] = row["program"]
        finally:
            csv.field_size_limit(prev_limit)
        return out

    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "program" in data and "id" in data:
            return {str(data["id"]): data["program"]}
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items()}
        raise ValueError(f"Unrecognized JSON file format in {p}")

    raise ValueError(f"Unsupported candidate input format: {p}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Atomic best-program store for Santa 2026."
    )
    parser.add_argument("--store-dir", default="store")
    parser.add_argument("--puzzles", default="data/puzzles.csv")
    parser.add_argument("--practice", default="data/practice_puzzles.csv")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show current store coverage and totals.")

    p_ing = sub.add_parser("ingest", help="Verify and ingest candidate programs.")
    p_ing.add_argument("--input", required=True, help="CSV, dir of <id>.json, or JSON map.")
    p_ing.add_argument("--solver", required=True, help="Clean-room solver name.")
    p_ing.add_argument("--run-id", default=None, help="Optional run identifier.")
    p_ing.add_argument("--notes", default="", help="Optional notes.")
    p_ing.add_argument("--wandb", dest="wandb", action="store_true", default=None)
    p_ing.add_argument("--no-wandb", dest="wandb", action="store_false")

    p_exp = sub.add_parser("export", help="Export verified Kaggle submission CSV.")
    p_exp.add_argument("--out", required=True, help="Output CSV path.")
    p_exp.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow exporting when < 1,000 scored puzzles are in store.",
    )
    p_exp.add_argument("--wandb", dest="wandb", action="store_true", default=None)
    p_exp.add_argument("--no-wandb", dest="wandb", action="store_false")

    p_bak = sub.add_parser("backup", help="Create a full timestamped store snapshot.")
    p_bak.add_argument("--tag", default="manual")

    args = parser.parse_args(argv)
    store = BestProgramStore(
        store_dir=args.store_dir, puzzles_csv=args.puzzles, practice_csv=args.practice
    )

    if args.cmd == "status":
        print(json.dumps(store.status(), indent=2))
        return 0
    if args.cmd == "ingest":
        cands = load_candidates_from_path(args.input)
        res = store.ingest_many(
            cands, solver=args.solver, run_id=args.run_id, notes=args.notes
        )
        print(json.dumps(res.to_dict(), indent=2))
        try:
            from src.wandb_logger import log_store_ingest

            log_store_ingest(
                res.to_dict(),
                store.status(),
                solver=args.solver,
                run_id=args.run_id,
                input_path=args.input,
                notes=args.notes,
                explicit=args.wandb,
            )
        except Exception:
            pass
        return 0 if res.rejected_invalid == 0 else 2
    if args.cmd == "export":
        vres = store.export_submission(
            args.out, require_all_scored=not args.allow_partial
        )
        print(json.dumps(vres.to_summary_dict(), indent=2))
        try:
            from src.wandb_logger import log_store_export

            log_store_export(
                vres.to_summary_dict(),
                store.status(),
                out_path=args.out,
                explicit=args.wandb,
            )
        except Exception:
            pass
        return 0
    if args.cmd == "backup":
        bpath = store.create_backup(tag=args.tag)
        print(json.dumps({"backup_file": str(bpath)}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
