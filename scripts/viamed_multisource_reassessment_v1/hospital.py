"""Stream MIMIC record locators without copying result payloads or note text."""

import csv
import gzip
import io
import json
from pathlib import Path


# observed column, availability column, optional dictionary key, source row ID
SOURCES = {
    "labs": ("mimic-iv-3.1/hosp/labevents.csv.gz", "charttime", "storetime", "itemid", "labevent_id",
             "Laboratory result; storetime is the recorded result availability."),
    "radiology": ("mimic-iv-note-2.2/note/radiology.csv.gz", "charttime", "storetime", "", "note_id",
                  "Radiology report; storetime is used conservatively as the recorded report time."),
    "microbiology": ("mimic-iv-3.1/hosp/microbiologyevents.csv.gz", "charttime", "storetime", "test_itemid", "microevent_id",
                     "Stored microbiology record, not a reconstructed sequence of interim results."),
    "poe": ("mimic-iv-3.1/hosp/poe.csv.gz", "ordertime", "", "order_type", "poe_id",
            "Order event at ordertime. Separate result availability is not inferred."),
    "emar": ("mimic-iv-3.1/hosp/emar.csv.gz", "charttime", "storetime", "event_txt", "emar_id",
             "Medication documentation at storetime. Refer to source event status before inferring an administration."),
    "pharmacy": ("mimic-iv-3.1/hosp/pharmacy.csv.gz", "entertime", "", "", "pharmacy_id",
                 "Timestamped pharmacy entry. Prescription starttime and treatment effect are not inferred."),
}

COLUMNS = ("encounter_key", "source_row", "observed_at", "recorded_available_at", "code", "source_id")


def has_time(value):
    """Require an actual timestamp, not a date-only or missing field."""
    return len(value) >= 19 and value[4] == "-" and value[10] in (" ", "T") and value[13] == ":"


def build_hospital(data_root: Path, out_root: Path, lookup, sources=None):
    """Use lookup(subject_id, hadm_id, timestamp) to emit only permitted encounter records.

    The 1-based source row is the CSV record ordinal excluding the header, not
    the physical line number, since note CSV fields may contain newlines.
    """
    csv.field_size_limit(max(csv.field_size_limit(), 10 * 1024 * 1024))
    out_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    summary = {}
    for source in SOURCES if sources is None else sources:
        rel_path, observed, available, code, record_id, semantics = SOURCES[source]
        raw = data_root / rel_path
        result = out_root / f"hospital_{source}.tsv.gz"
        receipt = out_root / f"hospital_{source}.json"
        if result.exists() or receipt.exists():
            raise FileExistsError(result)
        seen = linked = bad_time = 0
        encounters = set()
        stat = raw.stat()
        with gzip.open(raw, "rt", newline="", encoding="utf-8") as source_file:
            rows = csv.reader(source_file)
            index = {field: i for i, field in enumerate(next(rows))}
            subject_col, admission_col, observed_col = (index[k] for k in ("subject_id", "hadm_id", observed))
            available_col = index[available] if available else None
            code_col = index.get(code)
            id_col = index.get(record_id)
            with result.open("xb") as binary, gzip.GzipFile(filename="", fileobj=binary, mode="wb", compresslevel=1, mtime=0) as packed:
                with io.TextIOWrapper(packed, encoding="utf-8", newline="") as target:
                    writer = csv.writer(target, delimiter="\t", lineterminator="\n")
                    writer.writerow(COLUMNS)
                    for seen, row in enumerate(rows, 1):
                        obs = row[observed_col]
                        ready = row[available_col] if available_col is not None else ""
                        clock = ready if available_col is not None else obs
                        if not has_time(obs) or not has_time(clock) or clock.replace("T", " ", 1) < obs.replace("T", " ", 1):
                            bad_time += 1
                            continue
                        subject, admission = row[subject_col], row[admission_col]
                        key = lookup(subject, admission, clock.replace("T", " ", 1))
                        if key is None:
                            continue
                        if lookup(subject, admission, obs.replace("T", " ", 1)) != key:
                            continue
                        writer.writerow((key, seen, obs, ready,
                                         row[code_col] if code_col is not None else "",
                                         row[id_col] if id_col is not None else ""))
                        linked += 1
                        encounters.add(key)
        after = raw.stat()
        if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise RuntimeError(f"Source changed while reading: {rel_path}")
        coverage = dict(table=rel_path, file=result.name, semantics=semantics, columns=COLUMNS,
                        observed_field=observed, available_field=available or None,
                        source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
                        source_rows=seen, rows_with_unusable_time=bad_time,
                        emitted_rows=linked, covered_encounters=len(encounters), bytes=result.stat().st_size)
        with receipt.open("x", encoding="utf-8") as handle:
            json.dump(coverage, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        summary[source] = coverage
    return summary
