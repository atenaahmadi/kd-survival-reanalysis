"""Leave-one-cancer-out training and clinical correlation (Section 2.3, Table 1).

A teacher and a student are trained on all cohorts but one and evaluated on the
held-out cohort without any epoch selection on it. Spearman p-values relate the
predicted risk (and raw survival time) to age, stage and gender.

A single model needs a shared input space, so the genes are intersected by
Ensembl ID across cohorts (each cohort has its own 6000 high-variance genes).
ACC is excluded because the released ACC matrix has no gene identifiers.

The student here uses observed survival time in its Cox loss. This differs from
the authors' do_pair_learning_distill, which builds risk sets from the teacher.

Requires download_tcga.py and download_clinical.py to have been run.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from KD.models import WeightLayer, DAPLModel
from KD.utils.tools import CIndex
import torch.nn as nn

CSV_FOLDER = 'data'
GENE_FOLDER = 'data/cancer_gene'
CLINICAL_FOLDER = 'data/clinical'
OUT_FOLDER = 'pth/collab'
SEED = 42
EPOCHS_TEACHER = 30
EPOCHS_STUDENT = 30


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def common_gene_space(cancers):
    """Ensembl IDs shared by all cohorts, and their row positions in each cohort."""
    id_sets = {}
    for c in cancers:
        expr = pd.read_csv(f'{GENE_FOLDER}/{c}_data.csv', index_col=0)
        id_sets[c] = expr.index.str.split('.').str[0]
    common = set(id_sets[cancers[0]])
    for c in cancers[1:]:
        common &= set(id_sets[c])
    common = sorted(common)
    print(f'Shared gene space across {len(cancers)} cohorts: {len(common)} genes (of 6000 per cohort).')
    positions = {}
    for c in cancers:
        pos_map = {eid: i for i, eid in enumerate(id_sets[c])}
        positions[c] = np.array([pos_map[g] for g in common])
    return common, positions


def load_cancer_arrays(cancer, positions_for_cancer):
    surv = pd.read_csv(f'{CSV_FOLDER}/gene/{cancer}.csv')
    gene = pd.read_csv(f'{GENE_FOLDER}/{cancer}_data.csv')  # columns = sample IDs, rows = genes
    X = np.stack([np.asarray(gene[sid])[positions_for_cancer] for sid in surv['sample_id']], axis=0)
    X = np.log(X + 1)
    t = surv['os_time'].values.astype(float)
    e = surv['os_status'].values.astype(float)
    return X, t, e, surv['sample_id'].values


class SimpleCoxMLP(nn.Module):
    """DAPLModel layers with a configurable input size."""
    def __init__(self, dim):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(dim, 3000), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(3000, 2000), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(2000, 200), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(200, 1),
        )

    def forward(self, x):
        return self.main(x)


def cox_loss(theta, y_time, y_status):
    theta = theta.reshape(-1)
    exp_theta = torch.exp(theta)
    R = (y_time.reshape(1, -1) >= y_time.reshape(-1, 1)).float()
    log_risk = torch.log(torch.sum(R * exp_theta.reshape(1, -1), dim=1))
    return -torch.mean(y_status * (theta - log_risk))


def train_teacher(dim, X, t, e, epochs=EPOCHS_TEACHER):
    """Fit the linear Cox teacher on the uncensored patients of the pooled cohorts."""
    uncensored = e == 1
    model = WeightLayer(dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.1)
    Xu, tu, eu = X[uncensored], t[uncensored], e[uncensored]
    n = Xu.shape[0]
    for epoch in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, 10):
            idx = perm[i:i + 10]
            xb = torch.FloatTensor(Xu[idx])
            theta = model(xb)
            loss = cox_loss(theta, torch.FloatTensor(tu[idx]), torch.FloatTensor(eu[idx]))
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def train_student_distill(teacher, dim, X, t, e, epochs=EPOCHS_STUDENT):
    model = SimpleCoxMLP(dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.1)
    n = X.shape[0]
    teacher.eval()
    for epoch in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, 10):
            idx = perm[i:i + 10]
            xb = torch.FloatTensor(X[idx])
            theta = model(xb)
            with torch.no_grad():
                target = teacher(xb).reshape(-1)
            loss_cox = cox_loss(theta.reshape(-1), torch.FloatTensor(t[idx]), torch.FloatTensor(e[idx]))
            loss_mse = torch.mean((theta.reshape(-1) - target) ** 2)
            loss = loss_cox + loss_mse
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def leave_one_out(all_cancers, held_out, common_ids, positions):
    train_cancers = [c for c in all_cancers if c != held_out]
    dim = len(common_ids)

    Xs, ts, es = [], [], []
    for c in train_cancers:
        X, t, e, _ = load_cancer_arrays(c, positions[c])
        Xs.append(X); ts.append(t); es.append(e)
    X_train = np.concatenate(Xs, axis=0)
    t_train = np.concatenate(ts, axis=0)
    e_train = np.concatenate(es, axis=0)
    print(f'[{held_out}] Training on {len(train_cancers)} other cohorts, {X_train.shape[0]} patients.')

    setup_seed(SEED)
    teacher = train_teacher(dim, X_train, t_train, e_train)
    student = train_student_distill(teacher, dim, X_train, t_train, e_train)

    X_test, t_test, e_test, sample_ids_test = load_cancer_arrays(held_out, positions[held_out])
    student.eval()
    with torch.no_grad():
        risk = student(torch.FloatTensor(X_test)).reshape(-1).numpy()
    ci = CIndex(risk, t_test, e_test)
    print(f'[{held_out}] C-index on the held-out cohort: {ci:.4f}')
    return risk, t_test, sample_ids_test, ci


def clinical_correlation(cancer, risk, surv_time, sample_ids):
    clin_path = f'{CLINICAL_FOLDER}/{cancer}_clinical.csv'
    if not os.path.exists(clin_path):
        print(f'[{cancer}] Clinical file not found; run download_clinical.py first.')
        return None
    clin = pd.read_csv(clin_path)
    clin['sample_id'] = clin['sample_id'].str[:12]  # patient-level barcode
    clin = clin.drop_duplicates('sample_id').set_index('sample_id')

    gender_map = {v: i for i, v in enumerate(sorted(clin['gender'].dropna().unique()))}
    clin['gender_num'] = clin['gender'].map(gender_map)
    stage_map = {v: i for i, v in enumerate(sorted(clin['stage'].dropna().unique()))}
    clin['stage_num'] = clin['stage'].map(stage_map)

    rows = []
    for sid, r, t in zip(sample_ids, risk, surv_time):
        sid_patient = sid[:12]  # same truncation on the expression side
        if sid_patient in clin.index:
            row = clin.loc[sid_patient]
            rows.append({'sample_id': sid_patient, 'risk': r, 'os_time': t,
                         'age': row['age'], 'gender_num': row['gender_num'], 'stage_num': row['stage_num']})

    merged = pd.DataFrame(rows)
    if merged.empty:
        print(f'[{cancer}] No matching patient IDs.')
        return None
    merged = merged.dropna(subset=['age', 'gender_num', 'stage_num'], how='all')

    result = {}
    for factor in ['age', 'stage_num', 'gender_num']:
        sub = merged.dropna(subset=[factor])
        if len(sub) < 3:
            result[f'pred_vs_{factor}'] = None
            result[f'time_vs_{factor}'] = None
            continue
        p1 = spearmanr(sub['risk'], sub[factor]).pvalue
        p2 = spearmanr(sub['os_time'], sub[factor]).pvalue
        result[f'pred_vs_{factor}'] = float(p1)
        result[f'time_vs_{factor}'] = float(p2)
    return result


if __name__ == '__main__':
    manifest_path = f'{CSV_FOLDER}/manifest.json'
    if not os.path.exists(manifest_path):
        print('data/manifest.json not found; run download_tcga.py first.')
        sys.exit(1)
    all_cancers = list(json.load(open(manifest_path)).keys())
    # manifest.json only lists cohorts fetched with download_tcga.py, so ACC is not included.
    if len(all_cancers) < 3:
        print(f'Only {len(all_cancers)} cohorts available; leave-one-cancer-out needs at least 3.')
        sys.exit(1)

    os.makedirs(OUT_FOLDER, exist_ok=True)
    common_ids, positions = common_gene_space(all_cancers)

    all_results = {}
    for held_out in all_cancers:
        try:
            risk, t_test, sample_ids_test, ci = leave_one_out(all_cancers, held_out, common_ids, positions)
            corr = clinical_correlation(held_out, risk, t_test, sample_ids_test)
            all_results[held_out] = {'cindex': ci, 'correlation_pvalues': corr}
        except Exception as e:
            print(f'[{held_out}] Failed: {type(e).__name__}: {e}')
            all_results[held_out] = {'error': str(e)}
        json.dump(all_results, open('multi_cancer_clinical_results.json', 'w'), indent=2, ensure_ascii=False)

    print('\n--- Summary ---')
    for c, r in all_results.items():
        print(c, r)
