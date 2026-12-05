"""Verify the files necessary for reproduction without installing extra packages."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent.parent
raw = ROOT / 'data' / 'raw'
proc = ROOT / 'data' / 'processed' / 'claims_model_draft.csv'
expected = ['claims_main.csv', 'data_dictionary.csv', 'payer_rules (1).csv']
print('Project:', ROOT)
for name in expected:
    file = raw / name
    print(('FOUND  ' if file.is_file() else 'MISSING'), 'raw/', name)
if not proc.is_file():
    raise SystemExit('Missing processed dataset: data/processed/claims_model_draft.csv')
with proc.open(newline='', encoding='utf-8-sig') as f:
    dr = csv.DictReader(f)
    required = {'claim_year', 'denial_target', 'documentation_completeness', 'payer_type'}
    missing = required - set(dr.fieldnames or [])
    if missing:
        raise SystemExit(f'Missing processed-dataset fields: {sorted(missing)}')
    rows = 0
    years = {}
    for row in dr:
        rows += 1
        years[row['claim_year']] = years.get(row['claim_year'], 0) + 1
print('Processed claims:', rows)
print('Claims by year:', years)
assert rows == 111512, f'Unexpected processed claims count: {rows}'
assert years.get('2024') == 16068, f'Unexpected 2024 holdout: {years.get("2024")}'
print('Processed-data verification: PASS')
