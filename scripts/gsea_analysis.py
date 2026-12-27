"""Gene set enrichment analysis of per-gene risk weights (Section 2.5 of the paper),
using KEGG, Reactome and WikiPathways through Enrichr (gseapy).

Assumption: the per-gene risk score is the weight of the linear teacher (a linear
Cox model). The exact definition used by the authors is in their supplementary
material and was not used here. The script sends the top and bottom TOP_N genes
to Enrichr (over-representation analysis).

Only cohorts fetched with download_tcga.py are supported: the ACC matrix released
by the authors carries no gene identifiers.
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch

from KD.models import WeightLayer

GENE_FOLDER = 'data/cancer_gene'
OUT_FOLDER = 'pth/distill'
RESULT_FOLDER = 'data/gsea'
TOP_N = 150  # genes taken from each end of the ranking

GENE_SETS = ['KEGG_2021_Human', 'Reactome_2022', 'WikiPathway_2021_Human']


def ensembl_to_symbol(ensembl_ids, probemap):
    id_to_symbol = probemap.set_index(probemap['id'].str.split('.').str[0])['gene'].to_dict()
    return [id_to_symbol.get(e) for e in ensembl_ids]


def gene_risk_scores(cancer, dim):
    ckpt = f'{OUT_FOLDER}/{cancer}.pth'
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f'{ckpt} not found; run run_kd_multi.py for {cancer} first.')
    model = WeightLayer(dim)
    model.load_state_dict(torch.load(ckpt))
    weights = model.main.weight.detach().numpy().reshape(-1)  # one weight per input gene
    expr = pd.read_csv(f'{GENE_FOLDER}/{cancer}_data.csv', index_col=0)
    ensembl_ids = expr.index.tolist()
    assert len(weights) == len(ensembl_ids), 'Model input size does not match the number of genes.'
    return pd.DataFrame({'ensembl_id': ensembl_ids, 'risk_weight': weights})


def run_gsea(cancer, dim, probemap_path='data/raw_data/gencode_v22_probemap.tsv'):
    import gseapy as gp

    if not os.path.exists(probemap_path):
        raise FileNotFoundError('Local probeMap not found; run build_oncogene_location.py once '
                                                         '(it caches the file) or download it manually.')
    probemap = pd.read_csv(probemap_path, sep='\t')

    scores = gene_risk_scores(cancer, dim)
    scores['symbol'] = ensembl_to_symbol(scores['ensembl_id'].str.split('.').str[0], probemap)
    scores = scores.dropna(subset=['symbol']).drop_duplicates('symbol')
    scores = scores.sort_values('risk_weight', ascending=False)

    high_risk_genes = scores.head(TOP_N)['symbol'].tolist()
    low_risk_genes = scores.tail(TOP_N)['symbol'].tolist()

    os.makedirs(RESULT_FOLDER, exist_ok=True)
    results = {}
    for label, genes in [('high_risk', high_risk_genes), ('low_risk', low_risk_genes)]:
        enr = gp.enrichr(gene_list=genes, gene_sets=GENE_SETS, organism='human', outdir=None)
        out_path = f'{RESULT_FOLDER}/{cancer}_{label}_gsea.csv'
        enr.results.to_csv(out_path, index=False)
        results[label] = out_path
        print(f'[{cancer}] {label}: {len(genes)} genes -> {out_path}')
    return results


if __name__ == '__main__':
    manifest_path = 'data/manifest.json'
    if len(sys.argv) > 1:
        targets = sys.argv[1:]
    elif os.path.exists(manifest_path):
        targets = list(json.load(open(manifest_path)).keys())
    else:
        print('No cohorts given and data/manifest.json does not exist.')
        sys.exit(1)

    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    for cancer in targets:
        if cancer not in manifest:
            print(f'[{cancer}] Not in the manifest (input size unknown); skipped.')
            continue
        try:
            run_gsea(cancer, manifest[cancer])
        except ImportError:
            print('gseapy is not installed: pip install gseapy')
            break
        except Exception as e:
            print(f'[{cancer}] Failed: {type(e).__name__}: {e}')
