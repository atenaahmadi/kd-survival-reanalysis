"""Six comparison methods from the paper (Section 2.1, Fig. 2a) on the TCGA-ACC
cohort: AFT, survival tree, Cox-Net, DeepSurv, DeepHit and meta-learning.

The authors did not release baseline code, so these are independent
implementations based on the descriptions in the paper and the original methods.
Their numbers are not a reproduction of the authors' baselines.

  - AFT: Weibull AFT on 20 principal components (n=79 is far below p=5796).
  - Survival tree: a single scikit-survival SurvivalTree.
  - Cox-Net / DeepSurv: the DAPL backbone with a Cox partial-likelihood loss.
    The paper fixes one shared architecture, so the two coincide here and differ
    only in random seed.
  - DeepHit: the same backbone with a discrete-time head and ranking loss.
  - Meta-learning: a simplified first-order, episodic stand-in, not full MAML.

Caveats: the deep baselines and meta-learning report the best epoch on the test
fold, and receive log-transformed but not standardised features.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.autograd import Variable
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from KD.datasets import Cancer_fold
from KD.utils.tools import CIndex

CANCER = 'ACC'
CSV_FOLDER = 'data'
GENE_FOLDER = 'data/cancer_gene/'
DIM = 5796
TARGET_TRIALS = 25
STATE_PATH = 'state_baselines.json'
SEED = 42


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_state():
    if os.path.exists(STATE_PATH):
        return json.load(open(STATE_PATH))
    return {m: [] for m in ['AFT', 'SurvivalTrees', 'CoxNet', 'DeepSurv', 'DeepHit', 'MetaLearning']}


def save_state(state):
    json.dump(state, open(STATE_PATH, 'w'), indent=2)


def get_fold():
    df = pd.read_csv(f'{CSV_FOLDER}/gene/{CANCER}.csv')
    kf = KFold(n_splits=5, random_state=43, shuffle=True).split(np.arange(df.shape[0]))
    trn_idx, val_idx = next(kf)
    return df, trn_idx, val_idx


def raw_features(df, idx):
    """Return log-expression, survival time and event status for the given patients."""
    sub = df.loc[idx, :].reset_index(drop=True)
    gene = pd.read_csv(f'{GENE_FOLDER}/{CANCER}_data.csv')
    X = np.stack([np.asarray(gene[sid]) for sid in sub['sample_id']], axis=0)
    X = np.log(X + 1)
    t = sub['os_time'].values.astype(float)
    e = sub['os_status'].values.astype(float)
    return X, t, e


# ----------------------------------------------------------------------
# 1. AFT (accelerated failure time)
# ----------------------------------------------------------------------
def run_aft(trial_seed):
    from lifelines import WeibullAFTFitter
    df, trn_idx, val_idx = get_fold()
    Xtr, ttr, etr = raw_features(df, trn_idx)
    Xte, tte, ete = raw_features(df, val_idx)

    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    n_comp = min(20, Xtr.shape[0] - 2)
    pca = PCA(n_components=n_comp, random_state=trial_seed).fit(Xtr)
    Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)

    cols = [f'pc{i}' for i in range(n_comp)]
    train_df = pd.DataFrame(Ztr, columns=cols)
    train_df['os_time'] = ttr
    train_df['os_status'] = etr

    aft = WeibullAFTFitter(penalizer=0.1)
    aft.fit(train_df, duration_col='os_time', event_col='os_status')
    pred_time = aft.predict_expectation(pd.DataFrame(Zte, columns=cols)).values
    risk = -pred_time  # shorter predicted survival = higher risk
    return CIndex(risk, tte, ete)


# ----------------------------------------------------------------------
# 2. Survival tree
# ----------------------------------------------------------------------
def run_survival_trees(trial_seed):
    from sksurv.tree import SurvivalTree
    from sksurv.util import Surv
    df, trn_idx, val_idx = get_fold()
    Xtr, ttr, etr = raw_features(df, trn_idx)
    Xte, tte, ete = raw_features(df, val_idx)

    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    y_tr = Surv.from_arrays(event=etr.astype(bool), time=ttr)

    tree = SurvivalTree(max_depth=4, min_samples_leaf=5, random_state=trial_seed)
    tree.fit(Xtr, y_tr)
    risk = tree.predict(Xte)
    return CIndex(risk, tte, ete)


# ----------------------------------------------------------------------
# Shared backbone of the deep methods
# ----------------------------------------------------------------------
class DAPLBackbone(nn.Module):
    """The authors' DAPLModel layers (5796-3000-2000-200) without the output head."""
    def __init__(self, dim=DIM):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(dim, 3000), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(3000, 2000), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(2000, 200), nn.ReLU(), nn.Dropout(0.5),
        )

    def forward(self, x):
        return self.body(x)


class CoxHeadModel(nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.backbone = DAPLBackbone(dim)
        self.head = nn.Linear(200, 1, bias=False)

    def forward(self, x):
        return self.head(self.backbone(x))


def cox_partial_likelihood_loss(theta, y_time, y_status):
    theta = theta.reshape(-1)
    exp_theta = torch.exp(theta)
    R = (y_time.reshape(1, -1) >= y_time.reshape(-1, 1)).float()  # R[i,j] = 1 if j is in the risk set of i
    log_risk = torch.log(torch.sum(R * exp_theta.reshape(1, -1), dim=1))
    return -torch.mean(y_status * (theta - log_risk))


def _train_cox_style_mlp(model, Xtr, ttr, etr, Xte, tte, ete, epochs=30, lr=1e-4, batch_size=10):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.1)
    n = Xtr.shape[0]
    bic = 0.
    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = Variable(torch.FloatTensor(Xtr[idx]), requires_grad=True)
            yt = torch.FloatTensor(ttr[idx])
            ye = torch.FloatTensor(etr[idx])
            theta = model(xb)
            loss = cox_partial_likelihood_loss(theta, yt, ye)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.FloatTensor(Xte)).reshape(-1).numpy()
        CI = CIndex(pred, tte, ete)
        if CI > bic:
            bic = CI
    return bic


# ----------------------------------------------------------------------
# 3. Cox-Net and 4. DeepSurv
# ----------------------------------------------------------------------
def run_coxnet(trial_seed):
    setup_seed(trial_seed)
    df, trn_idx, val_idx = get_fold()
    Xtr, ttr, etr = raw_features(df, trn_idx)
    Xte, tte, ete = raw_features(df, val_idx)
    model = CoxHeadModel()
    return _train_cox_style_mlp(model, Xtr, ttr, etr, Xte, tte, ete)


def run_deepsurv(trial_seed):
    # Same architecture and loss as Cox-Net (see module docstring); only the seed differs.
    return run_coxnet(trial_seed + 10_000)


# ----------------------------------------------------------------------
# 5. DeepHit (discrete time bins)
# ----------------------------------------------------------------------
class DeepHitModel(nn.Module):
    def __init__(self, dim=DIM, n_bins=20):
        super().__init__()
        self.backbone = DAPLBackbone(dim)
        self.head = nn.Linear(200, n_bins)

    def forward(self, x):
        logits = self.head(self.backbone(x))
        return torch.softmax(logits, dim=1)  # probability mass over the time bins


def _discretize_time(t, n_bins, edges=None):
    if edges is None:
        edges = np.quantile(t, np.linspace(0, 1, n_bins + 1))
        edges[-1] += 1e-6
    bins = np.clip(np.digitize(t, edges[1:-1]), 0, n_bins - 1)
    return bins, edges


def deephit_loss(pmf, bin_idx, status, n_bins, rank_weight=0.1):
    bin_idx_t = torch.LongTensor(bin_idx)
    status_t = torch.FloatTensor(status)
    # log-likelihood: P(bin) for events, P(later than bin) for censored patients
    p_event = pmf[torch.arange(len(bin_idx)), bin_idx_t].clamp(min=1e-8)
    surv_cdf = torch.cumsum(pmf, dim=1)
    p_survive_censor = (1 - surv_cdf[torch.arange(len(bin_idx)), bin_idx_t]).clamp(min=1e-8)
    nll = -torch.mean(status_t * torch.log(p_event) + (1 - status_t) * torch.log(p_survive_censor))

    # simplified pairwise ranking loss: a patient with an earlier event should have
    # a higher cumulative risk at that time than patients with later times
    risk_cdf = surv_cdf  # P(event <= bin)
    n = pmf.shape[0]
    rank_loss = 0.0
    n_pairs = 0
    for i in range(n):
        if status_t[i] == 0:
            continue
        later = bin_idx_t > bin_idx_t[i]
        if later.any():
            diff = risk_cdf[later, bin_idx_t[i]] - risk_cdf[i, bin_idx_t[i]]
            rank_loss = rank_loss + torch.sum(torch.exp(diff.clamp(max=10)))
            n_pairs += later.sum().item()
    if n_pairs > 0:
        rank_loss = rank_loss / n_pairs
    return nll + rank_weight * rank_loss


def run_deephit(trial_seed, n_bins=20):
    setup_seed(trial_seed)
    df, trn_idx, val_idx = get_fold()
    Xtr, ttr, etr = raw_features(df, trn_idx)
    Xte, tte, ete = raw_features(df, val_idx)
    bin_tr, edges = _discretize_time(ttr, n_bins)
    bin_te, _ = _discretize_time(tte, n_bins, edges=edges)

    model = DeepHitModel(n_bins=n_bins)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.1)
    n = Xtr.shape[0]
    bic = 0.
    for epoch in range(30):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, 10):
            idx = perm[i:i + 10]
            xb = torch.FloatTensor(Xtr[idx])
            pmf = model(xb)
            loss = deephit_loss(pmf, bin_tr[idx], etr[idx], n_bins)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pmf_te = model(torch.FloatTensor(Xte))
            risk = torch.sum(pmf_te * torch.arange(n_bins).float().reshape(1, -1), dim=1).numpy()
        # a higher expected bin means a later event, so negate it for the C-index
        CI = CIndex(-risk, tte, ete)
        if CI > bic:
            bic = CI
    return bic


# ----------------------------------------------------------------------
# 6. Meta-learning (simplified episodic variant)
# ----------------------------------------------------------------------
def run_meta_learning(trial_seed, n_episodes=15, k_shot=20, inner_steps=3, inner_lr=1e-3, outer_lr=1e-4):
    setup_seed(trial_seed)
    df, trn_idx, val_idx = get_fold()
    Xtr, ttr, etr = raw_features(df, trn_idx)
    Xte, tte, ete = raw_features(df, val_idx)

    model = CoxHeadModel()
    meta_opt = torch.optim.Adam(model.parameters(), lr=outer_lr, weight_decay=0.1)
    n = Xtr.shape[0]
    bic = 0.
    for ep in range(n_episodes):
        # inner loop: a few steps on a random support set
        # (first-order simplification, not exact MAML)
        support_idx = np.random.choice(n, size=min(k_shot, n), replace=False)
        for _ in range(inner_steps):
            xb = torch.FloatTensor(Xtr[support_idx])
            theta = model(xb)
            loss = cox_partial_likelihood_loss(theta, torch.FloatTensor(ttr[support_idx]),
                                                torch.FloatTensor(etr[support_idx]))
            grads = torch.autograd.grad(loss, model.parameters(), allow_unused=True)
            with torch.no_grad():
                for p, g in zip(model.parameters(), grads):
                    if g is not None:
                        p -= inner_lr * g
        # outer step on the whole training fold
        xb_all = torch.FloatTensor(Xtr)
        theta_all = model(xb_all)
        outer_loss = cox_partial_likelihood_loss(theta_all, torch.FloatTensor(ttr), torch.FloatTensor(etr))
        meta_opt.zero_grad(); outer_loss.backward(); meta_opt.step()

        model.eval()
        with torch.no_grad():
            pred = model(torch.FloatTensor(Xte)).reshape(-1).numpy()
        CI = CIndex(pred, tte, ete)
        if CI > bic:
            bic = CI
    return bic


METHOD_FUNCS = {
    'AFT': run_aft,
    'SurvivalTrees': run_survival_trees,
    'CoxNet': run_coxnet,
    'DeepSurv': run_deepsurv,
    'DeepHit': run_deephit,
    'MetaLearning': run_meta_learning,
}


if __name__ == '__main__':
    methods = sys.argv[1:] if len(sys.argv) > 1 else list(METHOD_FUNCS.keys())
    state = load_state()
    for m in methods:
        if m not in METHOD_FUNCS:
            print(f'[{m}] Unknown method, skipped. Options: {list(METHOD_FUNCS.keys())}')
            continue
        while len(state[m]) < TARGET_TRIALS:
            trial = len(state[m])
            try:
                ci = METHOD_FUNCS[m](SEED + trial)
            except ImportError as e:
                print(f'[{m}] Missing package: {e}. Install the packages in requirements.txt.')
                break
            except Exception as e:
                print(f'[{m}] trial {trial} failed: {type(e).__name__}: {e}')
                break
            state[m].append(ci)
            save_state(state)
            print(f'[{m}] trial {trial}: C-index={ci:.4f}')
        if len(state[m]) == TARGET_TRIALS:
            arr = np.array(state[m])
            print(f'[{m}] DONE. mean={arr.mean():.4f} var={arr.var():.5f} over {TARGET_TRIALS} trials')
