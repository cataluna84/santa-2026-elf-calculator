#!/usr/bin/env python3
"""Wave 47: scan downloaded public program files, verify, merge with our head.

Data-only: every downloaded file is parsed with csv/json readers only; nothing is
executed or imported from the downloads. Verification is src.verifier (our own).
Outputs land in this run folder; nothing here touches store/ or submissions/.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/wave47_public_frontier_merge"
sys.path.insert(0, str(ROOT))

from src.verifier import load_puzzles, verify_program  # noqa: E402

PID_RE = re.compile(r"^scored_\d{4}$")
MAX_CSV_FIELD = 16 * 1024 * 1024

# Immediate sources, in tie-break priority order (best public LB first, then
# datasets by the savings credited in the public frontier notebooks' credits tables).
SOURCES = [
    # kind, folder, author, ref, stated license
    ("notebook", "kernels/goodpjw2008__santa-2026-gap-guided-gpu-rebuild-lb-123-757", "goodpjw2008", "goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-123-757", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/ozertuu__santa-2026-public-frontier-lb-123-758", "ozertuu", "ozertuu/santa-2026-public-frontier-lb-123-758", "Apache 2.0 (notebook badge)"),
    ("notebook", "kernels/kirilltym__123-758-four-cpu-shortcuts-register-explorer", "kirilltym", "kirilltym/123-758-four-cpu-shortcuts-register-explorer", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/siemmebrahtu__lb-123-758-verified-public-merge-what-changed", "siemmebrahtu", "siemmebrahtu/lb-123-758-verified-public-merge-what-changed", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/sefacicek46__santa-2026-hyperwalk-pollard-rho-lb-123-758", "sefacicek46", "sefacicek46/santa-2026-hyperwalk-pollard-rho-lb-123-758", "Apache 2.0"),
    ("notebook", "kernels/viktorbarbarich__search-animated-in-3blue1brown-style-123-762", "viktorbarbarich", "viktorbarbarich/search-animated-in-3blue1brown-style-123-762", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/jinusun__santa-2026-lb-123-762-register-wall-atlas", "jinusun", "jinusun/santa-2026-lb-123-762-register-wall-atlas", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/gamerdsinghvi__santa-2026-triwalk-live-annealing-lb-123-762", "gamerdsinghvi", "gamerdsinghvi/santa-2026-triwalk-live-annealing-lb-123-762", "Apache 2.0 (dataset LICENSE.txt)"),
    ("notebook", "kernels/dennis6886__santa-2026-elf-calculator-public-merge", "dennis6886", "dennis6886/santa-2026-elf-calculator-public-merge", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/yummyummy__santa-merge-123-775-verified-exact-lab", "yummyummy", "yummyummy/santa-merge-123-775-verified-exact-lab", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/hamatz__santa-2026-public-frontier-lb-123-776", "hamatz", "hamatz/santa-2026-public-frontier-lb-123-776", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/bytetraveller__santa-2026-123779-verified-frontier", "bytetraveller", "bytetraveller/santa-2026-123779-verified-frontier", "Apache 2.0 / Kaggle public"),
    ("notebook", "kernels/omralinovtllama__santa-2026-20-dead-ends-measured-lb-123-779", "omralinovtllama", "omralinovtllama/santa-2026-20-dead-ends-measured-lb-123-779", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/suyongan__santa-2026-elf-calculator-125303-programs", "suyongan", "suyongan/santa-2026-elf-calculator-125303-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/goodpjw2008__santa-2026-dag-lns-programs", "goodpjw2008", "goodpjw2008/santa-2026-dag-lns-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/goodpjw2008__squares-in-squares-union-register-packings", "goodpjw2008", "goodpjw2008/squares-in-squares-union-register-packings", "Apache 2.0 + MIT components (LICENSE files)"),
    ("dataset", "datasets/b05204047elias__santa-2026-basin-lineage-programs", "b05204047elias", "b05204047elias/santa-2026-basin-lineage-programs", "Apache 2.0 / Kaggle public (openly licensed community merge)"),
    ("dataset", "datasets/sefacicek46__santa-2026-hyperwalk-programs-127988", "sefacicek46", "sefacicek46/santa-2026-hyperwalk-programs-127988", "Apache 2.0 (LICENSE-APACHE-2.0.txt)"),
    ("dataset", "datasets/fleongg__santa-2026-slow-cooling-engine-and-programs", "fleongg", "fleongg/santa-2026-slow-cooling-engine-and-programs", "Apache 2.0 (LICENSE file)"),
    ("dataset", "datasets/vibekaggler__santa-2026-v216-frontier-126756", "vibekaggler", "vibekaggler/santa-2026-v216-frontier-126756", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/hillsidecollective__santa-2026-elf-r27-frontier", "hillsidecollective", "hillsidecollective/santa-2026-elf-r27-frontier", "CC0-1.0 / Apache-2.0 (README)"),
    ("dataset", "datasets/alexchilton__santa-2026-rudolph-programs", "alexchilton", "alexchilton/santa-2026-rudolph-programs", "CC0 1.0 (per downstream credits)"),
    ("dataset", "datasets/hillsidecollective__hillside-santa-2026-frontier", "hillsidecollective", "hillsidecollective/hillside-santa-2026-frontier", "CC0-1.0 / Apache-2.0 (README)"),
    ("dataset", "datasets/deepios__santa-2026-verified-frontier-124849", "deepios", "deepios/santa-2026-verified-frontier-124849", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/jeminm__santa-2026-elf-calculator-13-shorter-programs", "jeminm", "jeminm/santa-2026-elf-calculator-13-shorter-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/b05204047elias__santa-2026-division-physics-programs", "b05204047elias", "b05204047elias/santa-2026-division-physics-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/b05204047elias__santa-2026-bounds-triage-programs", "b05204047elias", "b05204047elias/santa-2026-bounds-triage-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/firefir__santa-2026-verified-frontier-125235", "firefir", "firefir/santa-2026-verified-frontier-125235", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/gamerdsinghvi__santa-2026-125020-programs", "gamerdsinghvi", "gamerdsinghvi/santa-2026-125020-programs", "Apache 2.0 (LICENSE.txt)"),
    ("dataset", "datasets/asteriospanoras__santa-2026-elf-programs-and-experiments", "asteriospanoras", "asteriospanoras/santa-2026-elf-programs-and-experiments", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/viktorbarbarich__santa-2026-value-graph-lns-programs", "viktorbarbarich", "viktorbarbarich/santa-2026-value-graph-lns-programs", "CC0 1.0 (per georgymamarin sources.csv)"),
    ("dataset", "datasets/royalacecat__santa-2026-verified-frontier-inputs-126963", "royalacecat", "royalacecat/santa-2026-verified-frontier-inputs-126963", "Apache 2.0 (LICENSE file)"),
    ("dataset", "datasets/royalacecat__santa-2026-fusion-frontier-data", "royalacecat", "royalacecat/santa-2026-fusion-frontier-data", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/royalacecat__santa-2026-local-search-patches-126887", "royalacecat", "royalacecat/santa-2026-local-search-patches-126887", "Apache 2.0 (LICENSE file)"),
    ("dataset", "datasets/ishankarnick__santa-2026-frontier-programs", "ishankarnick", "ishankarnick/santa-2026-frontier-programs", "Apache 2.0 (README)"),
    ("dataset", "datasets/wyhgoodjob__santa-2026-verified-delta-programs", "wyhgoodjob", "wyhgoodjob/santa-2026-verified-delta-programs", "Apache 2.0 (CREDITS.md)"),
    ("dataset", "datasets/yamakawanin__santa-2026-verified-submission-programs", "yamakawanin", "yamakawanin/santa-2026-verified-submission-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/mufasasimon__santa-2026-annealed-programs", "mufasasimon", "mufasasimon/santa-2026-annealed-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/aristophanivan__santa-2026-slowcool-124153", "aristophanivan", "aristophanivan/santa-2026-slowcool-124153", "Apache-2.0 / CC0 where stated (README)"),
    ("dataset", "datasets/hanifnoerrofiq__santa-2026-elf-calculator-peephole-programs", "hanifnoerrofiq", "hanifnoerrofiq/santa-2026-elf-calculator-peephole-programs", "Apache 2.0 (LICENSE.txt)"),
    ("dataset", "datasets/ghazarosbarseghyan91__santa-2026-kg-state", "ghazarosbarseghyan91", "ghazarosbarseghyan91/santa-2026-kg-state", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/georgymamarin__santa-2026-two-program-lineages", "georgymamarin", "georgymamarin/santa-2026-two-program-lineages", "Apache 2.0 / Kaggle public (per-source licenses in sources.csv)"),
    ("dataset", "datasets/ozertuu__santa-2026-sota-portfolio-programs", "ozertuu", "ozertuu/santa-2026-sota-portfolio-programs", "Apache 2.0 / Kaggle public"),
    ("dataset", "datasets/zhurunda__santa-2026-verified-frontier-programs", "zhurunda", "zhurunda/santa-2026-verified-frontier-programs", "Apache 2.0 / Kaggle public"),
]

TEXT_EXT = {".csv", ".tsv", ".json", ".jsonl", ".txt"}


def canonical_text(raw: str) -> str | None:
    """json.loads a program cell and re-serialize compactly; None if not a JSON list."""
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    if type(obj) is not list or not obj:
        return None
    try:
        return json.dumps(obj, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def extract_from_csv(path: Path, out: dict, stats: dict) -> None:
    with open(path, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return
        fields = [(fn or "").strip().lower() for fn in reader.fieldnames]
        if "id" not in fields or "program" not in fields:
            stats.setdefault("skipped_no_id_program", []).append(str(path))
            return
        col_id = reader.fieldnames[fields.index("id")]
        col_prog = reader.fieldnames[fields.index("program")]
        n = 0
        for row in reader:
            pid = (row.get(col_id) or "").strip()
            raw = row.get(col_prog)
            if not pid or not raw or not PID_RE.match(pid):
                continue
            canon = canonical_text(raw)
            if canon is None:
                stats["parse_errors"] += 1
                continue
            out.setdefault(pid, {})[canon] = True
            n += 1
        if n:
            stats["rows"] += n


def _harvest_json_obj(obj, out: dict, stats: dict) -> None:
    if isinstance(obj, dict):
        prog_keys = [k for k in ("program", "programs") if k in obj]
        if "id" in obj and prog_keys:
            pid = str(obj["id"]).strip()
            if PID_RE.match(pid):
                p = obj[prog_keys[0]]
                if isinstance(p, list):
                    try:
                        canon = json.dumps(p, separators=(",", ":"))
                    except (TypeError, ValueError):
                        return
                    out.setdefault(pid, {})[canon] = True
                    stats["rows"] += 1
            return
        for k, v in obj.items():
            if PID_RE.match(str(k)) and isinstance(v, list):
                try:
                    canon = json.dumps(v, separators=(",", ":"))
                except (TypeError, ValueError):
                    continue
                out.setdefault(str(k), {})[canon] = True
                stats["rows"] += 1
            elif isinstance(v, (dict, list)):
                _harvest_json_obj(v, out, stats)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _harvest_json_obj(item, out, stats)


def _harvest_json_lines(stream, out: dict, stats: dict) -> None:
    # Bound each record, not the whole file. Never parse an oversized record's tail.
    limit = MAX_CSV_FIELD + 2  # allow CRLF
    while line := stream.readline(limit):
        record = line.removesuffix(b"\n").removesuffix(b"\r")
        if len(record) > MAX_CSV_FIELD:
            stats["parse_errors"] += 1
            while line and not line.endswith(b"\n"):
                line = stream.readline(limit)
            continue
        if not record.strip():
            continue
        try:
            _harvest_json_obj(json.loads(record.decode("utf-8")), out, stats)
        except (ValueError, RecursionError):
            stats["parse_errors"] += 1


def extract_from_json(path: Path, out: dict, stats: dict) -> None:
    before = stats["rows"]
    try:
        if path.suffix.lower() == ".jsonl":
            with path.open("rb") as f:
                _harvest_json_lines(f, out, stats)
        else:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read(MAX_CSV_FIELD + 1)
            if len(text) > MAX_CSV_FIELD:
                return
            _harvest_json_obj(json.loads(text), out, stats)
    except (ValueError, OSError, RecursionError):
        stats["parse_errors"] += 1
        return
    if stats["rows"] == before:
        stats.setdefault("skipped_no_id_program", []).append(str(path))


def main() -> None:
    if not __debug__:
        raise ValueError("Requires assertions")
    puzzles = load_puzzles(ROOT / "data/puzzles.csv")
    csv.field_size_limit(MAX_CSV_FIELD)

    # --- our clean-room head (read-only reference) ---
    ours: dict[str, str] = {}
    with open(ROOT / "submissions/cleanroom_wave8_current.csv", "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            canon = canonical_text(row["program"])
            if canon is None:
                raise SystemExit(f"our head row {row['id']} failed canonical parse")
            assert row["id"] not in ours and verify_program(puzzles[row["id"]], canon).valid
            ours[row["id"]] = canon
    assert set(ours) == set(puzzles) and len(ours) == 1000, f"head rows: {len(ours)}"
    ours_len = {pid: len(json.loads(c)) for pid, c in ours.items()}
    print(f"our head: 1000 puzzles, {sum(ours_len.values())} ops")

    # --- scan every source folder ---
    per_source_candidates: dict[int, dict[str, dict[str, dict]]] = {}  # idx -> pid -> canon -> {}
    scan_report = []
    all_unique: dict[str, dict[str, str]] = {}  # pid -> canon -> first source ref
    total_rows = 0
    for idx, (kind, folder, author, ref, license_) in enumerate(SOURCES):
        src_dir = BASE / folder
        if not src_dir.is_dir():
            scan_report.append({"idx": idx, "ref": ref, "error": "folder missing"})
            continue
        stats = {"rows": 0, "parse_errors": 0}
        out: dict[str, dict[str, dict]] = {}
        files = sorted(
            p for p in src_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in TEXT_EXT
            and "sample_submission" not in p.name.lower()
        )
        for path in files:
            try:
                if path.suffix.lower() in (".json", ".jsonl"):
                    extract_from_json(path, out, stats)
                else:
                    extract_from_csv(path, out, stats)
            except (csv.Error, OSError) as exc:
                stats["parse_errors"] += 1
                print(f"  ! {path}: {exc}")
        per_source_candidates[idx] = out
        total_rows += stats["rows"]
        for pid, canons in out.items():
            for canon in canons:
                all_unique.setdefault(pid, {}).setdefault(canon, ref)
        scan_report.append({
            "idx": idx, "kind": kind, "ref": ref, "author": author,
            "license": license_, "files_scanned": len(files),
            "rows_with_scored_id": stats["rows"], "parse_errors": stats["parse_errors"],
            "puzzles": len(out),
        })
        print(f"[{idx:02d}] {ref}: {len(files)} files, {stats['rows']} rows, {len(out)} puzzles, {stats['parse_errors']} parse errors")

    n_unique = sum(len(v) for v in all_unique.values())
    print(f"total candidate rows: {total_rows}, unique (pid,program): {n_unique}")

    # --- verify every unique candidate ---
    valid_pairs: dict[str, dict[str, bool]] = {}
    invalid_count = 0
    invalid_examples: list[str] = []
    done = 0
    for pid, canons in all_unique.items():
        puzzle = puzzles.get(pid)
        if puzzle is None:
            invalid_count += len(canons)
            continue
        for canon in canons:
            vres = verify_program(puzzle, canon, compute_diagnostics=False)
            done += 1
            if vres.valid:
                valid_pairs.setdefault(pid, {})[canon] = True
            else:
                invalid_count += 1
                if len(invalid_examples) < 15:
                    invalid_examples.append(f"{pid}: {vres.error}")
        if done % 2000 == 0:
            print(f"  verified {done}/{n_unique} ...")
    print(f"verification: {done} unique candidates, {invalid_count} invalid")

    # --- pick per-puzzle best public candidate (shortest; ties by source priority) ---
    best_public: dict[str, tuple[int, str, int]] = {}  # pid -> (len, canon, source_idx)
    per_source_valid_counts: dict[int, int] = {i: 0 for i in range(len(SOURCES))}
    per_source_best_on: dict[int, int] = {i: 0 for i in range(len(SOURCES))}
    for idx, out in per_source_candidates.items():
        for pid, canons in out.items():
            if pid not in valid_pairs:
                continue
            for canon in canons:
                if canon not in valid_pairs[pid]:
                    continue
                per_source_valid_counts[idx] += 1
                ln = len(json.loads(canon))
                cur = best_public.get(pid)
                if cur is None or ln < cur[0]:
                    best_public[pid] = (ln, canon, idx)
    for pid, (ln, canon, idx) in best_public.items():
        per_source_best_on[idx] += 1

    # --- merge with our head: public wins only when strictly shorter ---
    attribution = []
    merged: dict[str, tuple[str, int]] = {}  # pid -> (origin, length)
    improvements_by_source: dict[int, dict[str, str]] = {}
    n_public = n_ours = 0
    saved = 0
    for pid in sorted(ours):
        olen = ours_len[pid]
        pub = best_public.get(pid)
        if pub is not None and pub[0] < olen:
            ln, canon, idx = pub
            merged[pid] = ("public", ln)
            improvements_by_source.setdefault(idx, {})[pid] = canon
            n_public += 1
            saved += olen - ln
            kind, folder, author, ref, license_ = SOURCES[idx]
            attribution.append([pid, olen, ln, "public", author, ref, kind, license_, folder])
        else:
            merged[pid] = ("ours", olen)
            n_ours += 1
            attribution.append([pid, olen, olen, "ours", "clean-room suite (ours)", "-", "ours", "-", "-"])

    merged_total = sum(v[1] for v in merged.values())
    print(f"merged: {n_ours} ours + {n_public} public, total {merged_total} ops (saved {saved} vs 135,665)")

    # --- write outputs ---
    out_dir = BASE / "scan_out"
    out_dir.mkdir(parents=True, exist_ok=False)
    with open(out_dir / "scan_report.json", "w") as f:
        json.dump({"sources": scan_report, "total_rows": total_rows,
                   "unique_candidates": n_unique, "invalid_candidates": invalid_count,
                   "invalid_examples": invalid_examples,
                   "per_source_valid": {SOURCES[i][3]: per_source_valid_counts.get(i, 0) for i in per_source_valid_counts},
                   "per_source_best_on": {SOURCES[i][3]: per_source_best_on.get(i, 0) for i in per_source_best_on}}, f, indent=2)
    with open(out_dir / "attribution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["puzzle_id", "ours_length", "chosen_length", "origin", "author", "source_ref", "source_kind", "license", "source_folder"])
        w.writerows(attribution)
    ing = BASE / "ingest"
    ing.mkdir(parents=True, exist_ok=False)
    for idx, pids in improvements_by_source.items():
        ref = SOURCES[idx][3]
        slug = ref.replace("/", "__")
        with open(ing / f"{idx:02d}_{slug}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in sorted(pids):
                w.writerow([pid, pids[pid]])
        print(f"ingest file: {idx:02d}_{slug}.csv -> {len(pids)} programs")

    # merged head preview (not the export; store export comes later)
    with open(out_dir / "merged_preview.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(ours):
            pub = best_public.get(pid)
            if pub is not None and pub[0] < ours_len[pid]:
                w.writerow([pid, pub[1]])
            else:
                w.writerow([pid, ours[pid]])

    print("scan complete; outputs in", out_dir)


if __name__ == "__main__":
    main()
