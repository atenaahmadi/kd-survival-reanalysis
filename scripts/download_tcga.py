"""Download TCGA cohorts from UCSC Xena and convert them to the layout used by the KD code.

For every cohort this writes the 6000 highest-variance genes, the survival table,
its uncensored subset, and the input size in data/manifest.json.

ACC is skipped by default so that the files shipped by the authors are not overwritten.

Usage:
    python download_tcga.py                  # the 18 cohorts other than ACC
    python download_tcga.py CESC COAD        # selected cohorts
"""
import gzip
import io
import json
import os
import sys

import pandas as pd
import requests

CANCERS = ["CESC", "COAD", "GBM", "HNSC", "KIRC", "LIHC", "LUAD", "LUSC", "PAAD",
           "PCPG", "PRAD", "SARC", "SKCM", "STAD", "TGCT", "THCA", "THYM", "UCEC"]
XENA_BASE = "https://gdc.xenahubs.net/download"
N_GENES = 6000


def fetch_tsv(filename, **kwargs):
    response = requests.get(f"{XENA_BASE}/{filename}", timeout=120)
    response.raise_for_status()
    return pd.read_csv(io.BytesIO(gzip.decompress(response.content)), sep="\t", **kwargs)


def download_tcga_cohort(cancer, gene_folder="data/cancer_gene", surv_folder="data/gene",
                         manifest_path="data/manifest.json"):
    os.makedirs(gene_folder, exist_ok=True)
    os.makedirs(surv_folder, exist_ok=True)

    try:
        expr = fetch_tsv(f"TCGA-{cancer}.htseq_fpkm.tsv.gz", index_col=0)
    except requests.exceptions.RequestException:
        expr = fetch_tsv(f"TCGA-{cancer}.star_fpkm-uq.tsv.gz", index_col=0)
    expr = (2 ** expr) - 1  # undo log2(x + 1)

    surv = fetch_tsv(f"TCGA-{cancer}.survival.tsv.gz")
    surv = surv.rename(columns={"sample": "sample_id", "OS": "os_status", "OS.time": "os_time"})
    surv["cancer_type"] = cancer
    surv = surv[["sample_id", "cancer_type", "os_status", "os_time"]].dropna()

    common = sorted(set(expr.columns) & set(surv.sample_id))
    expr = expr[common]
    surv = surv[surv.sample_id.isin(common)].reset_index(drop=True)
    expr = expr.loc[expr.var(axis=1).sort_values(ascending=False).head(N_GENES).index]

    expr.to_csv(f"{gene_folder}/{cancer}_data.csv")
    surv.to_csv(f"{surv_folder}/{cancer}.csv", index=False)
    surv[surv.os_status == 1].to_csv(f"{surv_folder}/{cancer}_Clean.csv", index=False)

    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    manifest[cancer] = int(expr.shape[0])
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[{cancer}] Saved {expr.shape[0]} genes x {len(common)} patients.")


if __name__ == "__main__":
    for name in sys.argv[1:] or CANCERS:
        try:
            download_tcga_cohort(name)
        except Exception as e:
            print(f"[{name}] Failed: {type(e).__name__}: {e}")
