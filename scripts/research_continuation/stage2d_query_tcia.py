import json, subprocess, os, time, csv

ROOT = os.environ.get("MEDRESTORE_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
OUT_DIR = os.path.join(ROOT, "reports/research_continuation/stage2d")
os.makedirs(OUT_DIR, exist_ok=True)

local_patients = [r['patient_id'] for r in csv.DictReader(open(os.path.join(ROOT, "reports/research_continuation/existing_patient_mapping.csv")))]

API_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v4"

for pid in local_patients:
    # Get studies
    url = f"{API_BASE}/getPatientStudy?Collection=LDCT-and-Projection-data&PatientID={pid}&format=json"
    outfile = os.path.join(OUT_DIR, f"tcia_study_{pid}.json")
    subprocess.run(["curl", "-s", url, "-o", outfile], check=True)
    time.sleep(0.3)
    
    # Get series
    url2 = f"{API_BASE}/getSeries?Collection=LDCT-and-Projection-data&PatientID={pid}&format=json"
    outfile2 = os.path.join(OUT_DIR, f"tcia_series_{pid}.json")
    subprocess.run(["curl", "-s", url2, "-o", outfile2], check=True)
    time.sleep(0.3)

print("Done querying TCIA API")
print(f"Studies files: {len([f for f in os.listdir(OUT_DIR) if f.startswith('tcia_study_')])}")
print(f"Series files: {len([f for f in os.listdir(OUT_DIR) if f.startswith('tcia_series_')])}")
