import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "scripts/01_extract_nura_gra.py",
    "scripts/02_standardise_structures.py",
    "scripts/03_scaffold_split.py",
    "scripts/04_generate_representations.py",
    "scripts/05_vif_analysis.py",
    "scripts/06_svm_baseline.py",
    "scripts/07_rf_feature_importance.py",
    "scripts/08_results_summary.py",
    "scripts/09_pic50_regression.py",
]

ROOT = Path(__file__).resolve().parent

for script in SCRIPTS:
    print(f"\n{'='*60}")
    print(f"Running {script}")
    print('='*60)
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
    if result.returncode != 0:
        print(f"\nERROR: {script} exited with code {result.returncode}. Stopping.")
        sys.exit(result.returncode)

print("\nAll scripts completed successfully.")
