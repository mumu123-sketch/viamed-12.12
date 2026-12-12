"""Build compact, patient-bound ICU row locators without copying clinical values."""

import csv
import gzip
import io
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path


POINT_TABLES = ("outputevents", "datetimeevents", "chartevents")
INTERVAL_TABLES = ("inputevents", "procedureevents", "ingredientevents")
FIELDS = (
    "encounter_key", "patient_key", "role", "first_record", "last_record",
    "min_available_time", "max_available_time",
)


@lru_cache(maxsize=8192)
def clock(value):
    """Canonical local source clock; blank or impossible timestamps stay unknown."""
    if not value or len(value) < 19 or value[10] not in " T":
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        return None
    if len(value) == 19 and value[10] == " ":
        return value
    return parsed.isoformat(sep=" ", timespec="microseconds").rstrip("0").rstrip(".")


def index_table(source, destination, index, interval):
    counters = Counter()
    covered, patients = set(), set()
    by_role = Counter()
    identity = source.stat()
    basis = ("starttime", "endtime", "storetime") if interval else ("charttime", "storetime")
    source_fields = ("stay_id", "subject_id", "hadm_id", *basis, "itemid")
    current = None
    with gzip.open(source, "rt", encoding="utf-8", newline="") as raw:
        records = csv.reader(raw)
        header = next(records)
        try:
            stay, subject, admission, *clocks, item = [header.index(name) for name in source_fields]
        except ValueError as error:
            raise ValueError(f"Incomplete ICU schema in {source.name}: {error}") from error
        min_width = max(stay, subject, admission, item, *clocks) + 1
        with destination.open("xb") as file, gzip.GzipFile(
            filename="", fileobj=file, mode="wb", mtime=0, compresslevel=2
        ) as zipped, io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            for ordinal, row in enumerate(records, 1):
                if len(row) < min_width:
                    counters["short_row"] += 1
                    continue
                case = index.get(row[stay])
                if case is None:
                    continue
                encounter_key, patient_key, role, raw_subject, raw_hadm, start, end = case
                if row[subject] != raw_subject or row[admission] != raw_hadm:
                    counters["identity_mismatch"] += 1
                    continue
                counters["patient_bound_rows"] += 1
                if not row[item]:
                    counters["missing_item"] += 1
                    continue
                times = [clock(row[col]) for col in clocks]
                if None in times:
                    counters["unknown_time"] += 1
                    continue
                if interval and times[1] < times[0]:
                    counters["reversed_interval"] += 1
                    continue
                visible = max(times)
                if not start <= times[0] or visible > end:
                    counters["outside_window"] += 1
                    continue
                counters["indexed_records"] += 1
                by_role[role] += 1
                if current is not None and current[0] == encounter_key and current[4] + 1 == ordinal:
                    current[4] = ordinal
                    current[5] = min(current[5], visible)
                    current[6] = max(current[6], visible)
                else:
                    if current is not None:
                        writer.writerow(current)
                    current = [encounter_key, patient_key, role, ordinal, ordinal, visible, visible]
                    counters["locator_runs"] += 1
                    covered.add(encounter_key)
                    patients.add(patient_key)
            if current is not None:
                writer.writerow(current)
    final_identity = source.stat()
    if (identity.st_size, identity.st_mtime_ns) != (final_identity.st_size, final_identity.st_mtime_ns):
        raise RuntimeError(f"ICU source changed during scan: {source.name}")
    return {
        "path": destination.name,
        "input_size": identity.st_size,
        "input_mtime_ns": identity.st_mtime_ns,
        "declared_availability_fields": list(basis),
        "record_ordinal": "one-based CSV data record, interval endpoints inclusive",
        "visibility": "max of retained source clocks per row; locator time bounds alone never authorize row visibility",
        "counts": dict(counters),
        "records_by_role": dict(by_role),
        "encounters": len(covered),
        "patients": len(patients),
    }


def build_icu(data_root, out_root, index):
    """Index source records of selected train/valid ICU encounters; test stays stay sealed."""
    data_root, out_root = Path(data_root), Path(out_root)
    module = data_root / "mimic-iv-3.1" / "icu"
    normalized = {}
    for stay, case in index.items():
        key, patient, role, subject, admission, start, end = case
        if role not in ("train", "valid"):
            raise ValueError(f"Unsupported ICU build role: {role}")
        start, end = clock(start), clock(end)
        if start is None or end is None or start >= end or not (subject and admission):
            raise ValueError("ICU index contains a stay without a valid admission and time window")
        normalized[stay] = (key, patient, role, subject, admission, start, end)

    results = {}
    for table in (*INTERVAL_TABLES, *POINT_TABLES):
        source = module / f"{table}.csv.gz"
        destination = out_root / f"icu_{table}_locators.csv.gz"
        if not source.is_file():
            results[table] = {"status": "source_missing"}
            continue
        info = index_table(source, destination, normalized, interval=table in INTERVAL_TABLES)
        results[table] = {
            "source": source.relative_to(data_root).as_posix(),
            "status": "source_rows_indexed",
            **info,
        }
    return {
        "tables": results,
        "locator_only": True,
        "clinical_labels_generated": False,
        "test_rows_emitted": False,
        "auxiliary_tables": {
            "icustays": "encounter anchors and exact identity join",
            "d_items": "item-id dictionary; validate task-specific interpretation separately",
            "caregiver": "metadata only; no model input",
        },
    }
