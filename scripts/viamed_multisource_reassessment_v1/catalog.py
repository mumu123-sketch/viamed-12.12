"""Catalog local sources without treating retrospective rows as observations."""
import csv
import gzip


RETROSPECTIVE = {'diagnosis', 'diagnoses_icd', 'drgcodes', 'discharge', 'discharge_detail'}
INDEXED = {'triage', 'vitalsign', 'medrecon', 'pyxis', 'record_list', 'machine_measurements',
           'labevents', 'radiology', 'microbiologyevents', 'poe', 'emar', 'pharmacy',
           'chartevents', 'datetimeevents', 'ingredientevents', 'inputevents', 'outputevents',
           'procedureevents'}


def source_catalog(data):
    sources = {}
    for path in sorted(data.rglob('*')):
        if not path.is_file() or not path.name.endswith(('.csv', '.csv.gz')):
            continue
        relative = str(path.relative_to(data))
        base = path.name.split('.')[0]
        if relative.startswith('mimic-iv-ed-demo'):
            kind = 'software_fixture_only'
        elif base in RETROSPECTIVE:
            kind = 'retrospective_reference_only'
        elif base in INDEXED:
            kind = 'normalized_or_linked_evidence'
        else:
            kind = 'encounter_join_dictionary_or_auxiliary_table'
        opener = gzip.open if path.name.endswith('.gz') else open
        with opener(path, 'rt', newline='') as stream:
            header = next(csv.reader(stream))
        stat = path.stat()
        sources[relative] = dict(use=kind, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, fields=header)
    return dict(table_count=len(sources), tables=sources)
