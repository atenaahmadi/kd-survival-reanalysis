"""
Resumable driver for the official KD (Knowledge Distillation for censored
survival analysis) pipeline, run on the real TCGA-ACC cohort shipped in the
authors' own repository (github.com/HiangX/KD).

Because each training round (fresh MLP student, 30 epochs, ~7 mini-batches)
takes ~90s on this CPU-only sandbox, and 25 rounds (~40 min) exceeds a single
execution window, this script checkpoints after every completed round to
state.json and can be re-invoked repeatedly until TARGET_ROUNDS is reached.

Stages faithfully follow KD/experiment/KD_Trainer.py:
  1) Teacher distillation: WeightLayer (linear Cox model) trained on the
     28 UNCENSORED ACC patients only (ACC_Clean.csv) -> unbiased hazards.
  2) Final training: for each of TARGET_ROUNDS independent trials, a fresh
     DAPLModel (MLP) is trained on the training fold of ALL 79 patients
     (censored + uncensored) using Cox partial-likelihood loss + MSE
     distillation loss against the teacher's hazards, then evaluated with
     the concordance index (C-index) on the held-out fold.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from KD.models import WeightLayer, DAPLModel
from KD.datasets import Cancer, Cancer_fold
from KD.utils import norm_data, do_final_learning, do_final_eval, do_pair_learning_distill

CANCER = 'ACC'
DIM = 5796
CSV_FOLDER = 'data'
GENE_FOLDER = 'data/cancer_gene/'
OUT_FOLDER = 'pth'
TARGET_ROUNDS = 25
TIME_BUDGET_SEC = 250  # stop starting new rounds after this much wall time per call
STATE_PATH = 'state.json'
SEED = 42


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            return json.load(f)
    return {'distilled': False, 'cidx': [], 'best_ic25': 0.0}


def save_state(state):
    with open(STATE_PATH, 'w') as f:
        json.dump(state, f, indent=2)


def run_distillation(state):
    if state['distilled']:
        print('[teacher] already distilled, skipping.')
        return
    print('[teacher] distilling unbiased hazards from the 28 uncensored ACC patients...')
    setup_seed(SEED)
    weight_model = WeightLayer(DIM)
    train_dataset = Cancer(f'{CSV_FOLDER}/gene/{CANCER}_Clean.csv', GENE_FOLDER, CANCER)
    test_dataset = Cancer(f'{CSV_FOLDER}/gene/{CANCER}.csv', GENE_FOLDER, CANCER)
    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
    val_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    x_test, ytime, ystatus = norm_data(test_loader)
    x_val, ytimeval, ystatusval = norm_data(val_loader)
    bic = 0
    for epoch in range(30):
        do_final_learning(weight_model, train_loader, lr_inner=1e-3, reg_scale=0.1)
        CI, _ = do_final_eval(weight_model, x_test, ytime, ystatus)
        if CI > bic:
            bic = CI
            torch.save(weight_model.state_dict(), f'{OUT_FOLDER}/distill/{CANCER}.pth')
    print(f'[teacher] best held-out C-index during distillation: {bic:.4f}')
    state['distilled'] = True
    save_state(state)


def run_final_rounds(state):
    weight_model = WeightLayer(DIM)
    weight_model.load_state_dict(torch.load(f'{OUT_FOLDER}/distill/{CANCER}.pth'))

    df = pd.read_csv(f'{CSV_FOLDER}/gene/{CANCER}.csv')
    kf = KFold(n_splits=5, random_state=43, shuffle=True).split(np.arange(df.shape[0]))
    trn_idx, val_idx = next(kf)
    test = df.loc[val_idx, :].reset_index(drop=True)
    test_dataset = Cancer_fold(test, GENE_FOLDER, CANCER)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    x_test, ytime, ystatus = norm_data(test_loader)

    start = time.time()
    round_idx = len(state['cidx'])
    while round_idx < TARGET_ROUNDS and (time.time() - start) < TIME_BUDGET_SEC:
        print(f'[student] ROUND {round_idx}')
        setup_seed(SEED + round_idx)  # vary init per round like the paper's repeated trials
        model = DAPLModel()
        train_se = df.loc[trn_idx.tolist(), :].reset_index(drop=True)
        train_dataset = Cancer_fold(train_se, GENE_FOLDER, CANCER)
        train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
        bic = 0
        for epoch in range(30):
            do_pair_learning_distill(weight_model, model, loader=train_loader, lr_inner=1e-4, reg_scale=0.1)
            CI, _ = do_final_eval(model, x_test, ytime, ystatus)
            if CI > bic:
                bic = CI
                if bic > state['best_ic25']:
                    state['best_ic25'] = bic
                    torch.save(model.state_dict(), f'{OUT_FOLDER}/final/{CANCER}.pth')
        state['cidx'].append(bic)
        save_state(state)
        print(f'[student] round {round_idx} best C-index: {bic:.4f}')
        round_idx += 1

    if round_idx >= TARGET_ROUNDS:
        av = sum(state['cidx']) / len(state['cidx'])
        var = np.var(state['cidx'])
        print(f'FINAL: {CANCER} mean C-index over {TARGET_ROUNDS} rounds = {av:.4f} (var={var:.5f})')
        print('DONE')
    else:
        print(f'[checkpoint] {round_idx}/{TARGET_ROUNDS} rounds completed so far. Re-run this script to continue.')


if __name__ == '__main__':
    os.makedirs(f'{OUT_FOLDER}/distill', exist_ok=True)
    os.makedirs(f'{OUT_FOLDER}/final', exist_ok=True)
    state = load_state()
    run_distillation(state)
    run_final_rounds(state)
