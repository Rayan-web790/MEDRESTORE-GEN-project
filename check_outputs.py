import os

# Check CSVs
csv_files = [
    'reports/pixel_validation/corrected/paired_slice_metrics.csv',
    'reports/pixel_validation/corrected/patient_pair_metrics.csv',
    'reports/pixel_validation/corrected/hu_statistics_corrected.csv'
]
base = 'F:\\MedRestore Gen project'
for f in csv_files:
    path = os.path.join(base, f)
    if os.path.exists(path):
        with open(path) as fh:
            lines = fh.readlines()
        print(f'{f}: {len(lines)} lines')
    else:
        print(f'{f}: MISSING')

# Check contact sheets
viz_dir = os.path.join(base, 'reports/pixel_validation/visualizations')
png_count = 0
for root, dirs, files in os.walk(viz_dir):
    for fn in files:
        if fn.endswith('.png'):
            png_count += 1
print(f'Total PNG files: {png_count}')

# Check HU stats content
hu_path = os.path.join(base, 'reports/pixel_validation/corrected/hu_statistics_corrected.csv')
if os.path.exists(hu_path):
    with open(hu_path) as fh:
        print('HU stats content:')
        for line in fh:
            print(' ', line.strip())