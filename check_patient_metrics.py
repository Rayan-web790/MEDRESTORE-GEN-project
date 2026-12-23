import csv
import os

base = 'F:\\MedRestore Gen project'
path = os.path.join(base, 'reports/pixel_validation/corrected/patient_pair_metrics.csv')

with open(path) as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f'Total rows: {len(rows)}')
print(f'Columns: {list(rows[0].keys()) if rows else "no rows"}')
for i, row in enumerate(rows[:5]):
    print(f'\\nRow {i}: patient_id={row["patient_id"]}, num_matched={row["num_matched_slices"]}, mean_mae={row["mean_mae_hu"]}')