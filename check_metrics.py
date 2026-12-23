import csv
import os

base = 'F:\\MedRestore Gen project'
path = os.path.join(base, 'reports/pixel_validation/corrected/paired_slice_metrics.csv')

with open(path) as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f'Total rows: {len(rows)}')
print(f'Columns: {list(rows[0].keys()) if rows else "no rows"}')

# Show first 3 rows
for i, row in enumerate(rows[:3]):
    print(f'\\nRow {i}:')
    for k in ['patient_id', 'full_slice_position', 'low_slice_position', 'slice_position_difference', 'mae_hu', 'rmse_hu', 'psnr']:
        print(f'  {k}: {row.get(k, "MISSING")}')

# Check for 0 values
mae_zero = sum(1 for r in rows if float(r.get('mae_hu', 0)) == 0)
rmse_zero = sum(1 for r in rows if float(r.get('rmse_hu', 0)) == 0)
print(f'\\nRows with mae_hu=0: {mae_zero}')
print(f'Rows with rmse_hu=0: {rmse_zero}')