"""Build oncogene location files (data/location/{cancer}_gene5.csv) so that the KDKA
branch of the paper can be run on cohorts other than ACC.

The authors published the location file for ACC but not the exact mapping used to
create it. This script uses a transparent substitute: gene symbol -> Ensembl ID
(GENCODE v22 probeMap from UCSC Xena) -> row position in {cancer}_data.csv.
Oncogenes outside the selected high-variance genes are skipped, never imputed.

Usage:
    python build_oncogene_location.py CESC COAD    # selected cohorts
    python build_oncogene_location.py              # every cohort in data/manifest.json
"""
import sys, os, json, gzip, io
import pandas as pd
import requests

CSV_FOLDER = 'data'
GENE_FOLDER = 'data/cancer_gene'
LOCATION_FOLDER = 'data/location'
ONCOGENE_TXT = 'data/raw_data/Oncogene_5.txt'
PROBEMAP_URL = 'https://raw.githubusercontent.com/ucscXena/xena-GDC-ETL/master/xena_gdc_etl/resources/gencode.v22.annotation.gene.probeMap'
PROBEMAP_CACHE = 'data/raw_data/gencode_v22_probemap.tsv'


def load_probemap():
    """Load the GENCODE v22 probeMap (column 'id' = Ensembl gene ID, 'gene' = symbol),
    downloading it once and caching it locally.
    """
    if os.path.exists(PROBEMAP_CACHE):
        return pd.read_csv(PROBEMAP_CACHE, sep='\t')
    r = requests.get(PROBEMAP_URL, timeout=120)
    r.raise_for_status()
    os.makedirs(os.path.dirname(PROBEMAP_CACHE), exist_ok=True)
    with open(PROBEMAP_CACHE, 'wb') as f:
        f.write(r.content)
    return pd.read_csv(PROBEMAP_CACHE, sep='\t')


def build_gene5(cancer, probemap):
    onco = pd.read_csv(ONCOGENE_TXT, sep='\t')
    genes_for_cancer = onco.loc[onco['Type'] == cancer, 'Gene_Name'].unique().tolist()
    if not genes_for_cancer:
        print(f'[{cancer}] No oncogene listed in Oncogene_5.txt for this cancer type; skipped.')
        return None

    data_path = f'{GENE_FOLDER}/{cancer}_data.csv'
    if not os.path.exists(data_path):
        print(f'[{cancer}] {data_path} not found; run download_tcga.py first.')
        return None
    expr = pd.read_csv(data_path, index_col=0)  # index = Ensembl ID with version; row order matches the file
    expr_id_noversion = expr.index.str.split('.').str[0]
    pos_by_ensembl = {eid: i for i, eid in enumerate(expr_id_noversion)}

    symbol_to_ensembl = probemap.set_index('gene')['id'].to_dict()

    rows = []
    for symbol in genes_for_cancer:
        ensembl = symbol_to_ensembl.get(symbol)
        if ensembl is None:
            continue
        ensembl_noversion = ensembl.split('.')[0]
        pos = pos_by_ensembl.get(ensembl_noversion)
        if pos is None:
            continue  # oncogene not among the selected high-variance genes
        rows.append({'gene': symbol, 'pos': pos})

    if not rows:
        print(f'[{cancer}] None of the {len(genes_for_cancer)} listed oncogenes were found in '
                    f'{data_path} (not among the selected high-variance genes). '
                    f'KDKA cannot be run for this cohort with this pipeline.')
        return None

    os.makedirs(LOCATION_FOLDER, exist_ok=True)
    out_path = f'{LOCATION_FOLDER}/{cancer}_gene5.csv'
    pd.DataFrame(rows).drop_duplicates('gene').to_csv(out_path, index=False)
    print(f'[{cancer}] Saved {len(rows)} oncogene locations -> {out_path}')
    return out_path


if __name__ == '__main__':
    manifest_path = f'{CSV_FOLDER}/manifest.json'
    if len(sys.argv) > 1:
        targets = sys.argv[1:]
    elif os.path.exists(manifest_path):
        with open(manifest_path) as f:
            targets = list(json.load(f).keys())
    else:
        print('No cohorts given and data/manifest.json does not exist.')
        sys.exit(1)

    try:
        probemap = load_probemap()
    except Exception as e:
        print(f'Could not download the probeMap: {type(e).__name__}: {e}')
        print('Run this script on a machine with internet access.')
        sys.exit(1)

    for cancer in targets:
        build_gene5(cancer, probemap)
