"""Run the authors' KD pipeline on several TCGA cohorts, one checkpoint per cohort.
Run download_tcga.py first.

Usage:
    python run_kd_multi.py              # every cohort in data/manifest.json
    python run_kd_multi.py CESC COAD    # selected cohorts

Each call works for about TIME_BUDGET_SEC seconds, saves its state and returns;
run the same command again to resume.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from torch.utils.data import DataLoader

from KD.models import WeightLayer, DAPLModel
from KD.datasets import Cancer, Cancer_fold
from KD.utils import norm_data, do_final_learning, do_final_eval, do_pair_learning_distill
import torch.nn as nn

def make_student(dim):
    model = DAPLModel()
    if dim != 5796:
        model.main[0] = nn.Linear(dim, 3000)
    return model

CSV_FOLDER = 'data'
GENE_FOLDER = 'data/cancer_gene/'
OUT_FOLDER = 'pth'
TARGET_ROUNDS = 25
TIME_BUDGET_SEC = 250
SEED = 42


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def state_path(cancer):
    return f'state_{cancer}.json'


def load_state(cancer):
    p = state_path(cancer)
    if os.path.exists(p):
        with open(p) as f:
            s = json.load(f)
    else:
        s = {'distilled': False, 'cidx': [], 'best_ic25': 0.0}
    # fields needed to resume distillation (also added to older state files)
    s.setdefault('distill_epoch', 0)
    s.setdefault('distill_best_ci', 0.0)
    return s


def save_state(cancer, state):
    with open(state_path(cancer), 'w') as f:
        json.dump(state, f, indent=2)


def run_distillation(cancer, dim, state):
    """Train the teacher, checkpointing after every epoch so that it can be resumed."""
    if state['distilled']:
        return
    setup_seed(SEED)
    weight_model = WeightLayer(dim)
    ckpt_best = f'{OUT_FOLDER}/distill/{cancer}.pth'  # best model (used by gsea_analysis.py)
    ckpt_latest = f'{OUT_FOLDER}/distill/{cancer}_latest.pth'  # latest weights (for resuming)
    if state['distill_epoch'] > 0 and os.path.exists(ckpt_latest):
        weight_model.load_state_dict(torch.load(ckpt_latest))
        print(f'[{cancer}] Resuming distillation at epoch {state["distill_epoch"]}/30 ...')
    else:
        print(f'[{cancer}] Starting teacher distillation...')

    train_dataset = Cancer(f'{CSV_FOLDER}/gene/{cancer}_Clean.csv', GENE_FOLDER, cancer)
    test_dataset = Cancer(f'{CSV_FOLDER}/gene/{cancer}.csv', GENE_FOLDER, cancer)
    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    x_test, ytime, ystatus = norm_data(test_loader)

    bic = state['distill_best_ci']
    start = time.time()
    for epoch in range(state['distill_epoch'], 30):
        do_final_learning(weight_model, train_loader, lr_inner=1e-3, reg_scale=0.1)
        CI, _ = do_final_eval(weight_model, x_test, ytime, ystatus)
        if CI > bic:
            bic = CI
            torch.save(weight_model.state_dict(), ckpt_best)
        torch.save(weight_model.state_dict(), ckpt_latest)
        state['distill_epoch'] = epoch + 1
        state['distill_best_ci'] = bic
        save_state(cancer, state)
        if (time.time() - start) > TIME_BUDGET_SEC:
            print(f'[{cancer}] Time budget reached at distillation epoch '
                        f'{state["distill_epoch"]}/30. Run again to continue.')
            return

    print(f'[{cancer}] Distillation finished. Best teacher C-index: {bic:.4f}')
    state['distilled'] = True
    save_state(cancer, state)


def run_final_rounds(cancer, dim, state):
    weight_model = WeightLayer(dim)
    weight_model.load_state_dict(torch.load(f'{OUT_FOLDER}/distill/{cancer}.pth'))

    df = pd.read_csv(f'{CSV_FOLDER}/gene/{cancer}.csv')
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, random_state=43, shuffle=True)
    trn_idx, val_idx = next(skf.split(np.arange(df.shape[0]), df['os_status']))
    test = df.loc[val_idx, :].reset_index(drop=True)
    test_dataset = Cancer_fold(test, GENE_FOLDER, cancer)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    x_test, ytime, ystatus = norm_data(test_loader)

    start = time.time()
    round_idx = len(state['cidx'])
    while round_idx < TARGET_ROUNDS and (time.time() - start) < TIME_BUDGET_SEC:
        setup_seed(SEED + round_idx)
        model = make_student(dim)
        train_se = df.loc[trn_idx.tolist(), :].reset_index(drop=True)
        train_dataset = Cancer_fold(train_se, GENE_FOLDER, cancer)
        train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
        bic = 0
        for epoch in range(30):
            do_pair_learning_distill(weight_model, model, loader=train_loader, lr_inner=1e-4, reg_scale=0.1)
            CI, _ = do_final_eval(model, x_test, ytime, ystatus)
            if CI > bic:
                bic = CI
                # keep best_ic25 up to date and save the best student
                if bic > state['best_ic25']:
                    state['best_ic25'] = bic
                    torch.save(model.state_dict(), f'{OUT_FOLDER}/final/{cancer}.pth')
        state['cidx'].append(bic)
        save_state(cancer, state)
        print(f'[{cancer}] round {round_idx}: {bic:.4f}')
        round_idx += 1

    done = round_idx >= TARGET_ROUNDS
    if done:
        av = float(np.mean(state['cidx']))
        var = float(np.var(state['cidx']))
        print(f'[{cancer}] DONE. mean={av:.4f} var={var:.5f} over {TARGET_ROUNDS} rounds')
    return done


if __name__ == '__main__':
    os.makedirs(f'{OUT_FOLDER}/distill', exist_ok=True)
    os.makedirs(f'{OUT_FOLDER}/final', exist_ok=True)

    manifest_path = f'{CSV_FOLDER}/manifest.json'
    if not os.path.exists(manifest_path):
        print('data/manifest.json not found. Run download_tcga.py first.')
        sys.exit(1)
    with open(manifest_path) as f:
        manifest = json.load(f)  # {cancer: dim}

    targets = sys.argv[1:] if len(sys.argv) > 1 else list(manifest.keys())
    summary = {}
    for cancer in targets:
        if cancer not in manifest:
            print(f'[{cancer}] Not in the manifest, skipped.')
            continue
        dim = manifest[cancer]
        state = load_state(cancer)
        run_distillation(cancer, dim, state)
        if not state['distilled']:
            print(f'[{cancer}] Distillation incomplete. Run again to continue.')
            summary[cancer] = {'rounds_done': 0, 'mean_cindex': None, 'complete': False}
            continue
        done = run_final_rounds(cancer, dim, state)
        summary[cancer] = {
            'rounds_done': len(state['cidx']),
            'mean_cindex': float(np.mean(state['cidx'])) if state['cidx'] else None,
            'complete': done,
        }

    with open('multi_cancer_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n--- Summary ---')
    for c, s in summary.items():
        print(c, s)
