"""Download age, gender and stage for each cohort from the cBioPortal public API.

Usage:
    python download_clinical.py CESC COAD    # selected cohorts
    python download_clinical.py              # every cohort in data/manifest.json
"""
import json
import os
import sys

import pandas as pd
import requests

CLINICAL_FOLDER = "data/clinical"
MANIFEST_PATH = "data/manifest.json"

# Studies whose ID does not follow the {cancer}_tcga pattern (COAD is merged with READ).
STUDY_OVERRIDES = {"COAD": "coadread_tcga"}

COLUMNS = {
    "age": ["AGE"],
    "gender": ["SEX", "GENDER"],
    "stage": ["AJCC_PATHOLOGIC_TUMOR_STAGE", "AJCC_PATHOLOGIC_TUMOR_STAGE_CODE",
              "CLINICAL_STAGE", "TUMOR_STAGE"],
}


def download_clinical(cancer, out_folder=CLINICAL_FOLDER):
    """Fetch patient-level clinical data for one cohort and save it as CSV."""
    study = STUDY_OVERRIDES.get(cancer, f"{cancer.lower()}_tcga")
    url = f"https://www.cbioportal.org/api/studies/{study}/clinical-data?clinicalDataType=PATIENT"
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    # The API returns one record per (patient, attribute, value); pivot to one row per patient.
    records = pd.DataFrame(response.json())
    if "clinicalAttributeId" not in records.columns:
        raise ValueError(f"Unexpected response from cBioPortal for {cancer}.")
    id_col = "patientId" if "patientId" in records.columns else "sampleId"
    wide = records.pivot_table(index=id_col, columns="clinicalAttributeId",
                               values="value", aggfunc="first")

    out = pd.DataFrame({"sample_id": wide.index})
    for name, candidates in COLUMNS.items():
        column = next((c for c in candidates if c in wide.columns), None)
        if column is None:
            print(f"[{cancer}] Warning: no {name} attribute found.")
        out[name] = wide[column].values if column else None

    os.makedirs(out_folder, exist_ok=True)
    out_path = f"{out_folder}/{cancer}_clinical.csv"
    out.drop_duplicates("sample_id").to_csv(out_path, index=False)
    print(f"[{cancer}] Saved {len(out)} patients to {out_path}")
    return out_path


def main(targets):
    if not targets:
        if not os.path.exists(MANIFEST_PATH):
            sys.exit("No cohorts given and data/manifest.json does not exist.")
        with open(MANIFEST_PATH) as f:
            targets = list(json.load(f))
    for cancer in targets:
        try:
            download_clinical(cancer)
        except Exception as e:
            print(f"[{cancer}] Failed: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
