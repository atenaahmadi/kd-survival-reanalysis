"""Resumable driver for the authors' KDKA pipeline (knowledge distillation plus
knowledge abduction) on TCGA-ACC, following KD/experiment/KDKA_Trainer.py.

  1. Distillation: the linear teacher is fitted on the 28 uncensored patients
     (checkpoint shared with run_kd_acc.py).
  2. Reasoning: a second linear model is fitted on literature oncogenes only
     (data/location/ACC_gene5.csv), 120 epochs.
  3. Student: DAPLModel trained with do_pair_learning_mix, whose Cox risk sets
     come from the reasoning model and whose MSE target is the teacher.

For ACC the authors' oncogene list holds a single gene (KRAS), so the reasoning
model has one input.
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
from KD.utils import norm_data, do_final_learning, do_final_eval, init_weight, do_pair_learning_mix

CANCER = 'ACC'
DIM = 5796
CSV_FOLDER = 'data'
GENE_FOLDER = 'data/cancer_gene/'
OUT_FOLDER = 'pth'
TARGET_ROUNDS = 25
TIME_BUDGET_SEC = 250
STATE_PATH = 'state_kdka.json'
SEED = 42


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            return json.load(f)
    return {'distilled': False, 'reasoned': False, 'cidx': [], 'best_ic25': 0.0}


def save_state(state):
    with open(STATE_PATH, 'w') as f:
        json.dump(state, f, indent=2)


def run_distillation(weight_model, state):
    """Load the teacher from run_kd_acc.py, or train it if there is no checkpoint."""
    ckpt = f'{OUT_FOLDER}/distill/{CANCER}.pth'
    if os.path.exists(ckpt):
        print('[teacher] Found the checkpoint from run_kd_acc.py, loaded.')
        weight_model.load_state_dict(torch.load(ckpt))
        state['distilled'] = True
        save_state(state)
        return
    print('[teacher] No checkpoint; distilling on the 28 uncensored patients...')
    setup_seed(SEED)
    train_dataset = Cancer(f'{CSV_FOLDER}/gene/{CANCER}_Clean.csv', GENE_FOLDER, CANCER)
    test_dataset = Cancer(f'{CSV_FOLDER}/gene/{CANCER}.csv', GENE_FOLDER, CANCER)
    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    x_test, ytime, ystatus = norm_data(test_loader)
    bic = 0
    for epoch in range(30):
        do_final_learning(weight_model, train_loader, lr_inner=1e-3, reg_scale=0.1)
        CI, _ = do_final_eval(weight_model, x_test, ytime, ystatus)
        if CI > bic:
            bic = CI
            torch.save(weight_model.state_dict(), ckpt)
    weight_model.load_state_dict(torch.load(ckpt))
    print(f'[teacher] Best teacher C-index: {bic:.4f}')
    state['distilled'] = True
    save_state(state)


def run_reasoning(reason_model, location, state):
    """Fit the reasoning model on the oncogene columns only."""
    ckpt = f'{OUT_FOLDER}/reason/{CANCER}.pth'
    if state['reasoned']:
        print('[reasoning] Already done, loading checkpoint.')
        reason_model.load_state_dict(torch.load(ckpt))
        return
    print(f'[reasoning] Training the reasoning model on {len(location)} oncogene(s)...')
    setup_seed(SEED)
    train_dataset = Cancer(f'{CSV_FOLDER}/gene/{CANCER}_Clean.csv', GENE_FOLDER, CANCER)
    test_dataset = Cancer(f'{CSV_FOLDER}/gene/{CANCER}.csv', GENE_FOLDER, CANCER)
    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    x_test, ytime, ystatus = norm_data(test_loader, location)
    bic = 0
    for epoch in range(120):
        init_weight(reason_model, location, train_loader, lr_inner=1e-3, reg_scale=0.1)
        CI, _ = do_final_eval(reason_model, x_test, ytime, ystatus)
        if CI > bic:
            bic = CI
            torch.save(reason_model.state_dict(), ckpt)
    reason_model.load_state_dict(torch.load(ckpt))
    print(f'[reasoning] Best C-index of the reasoning model: {bic:.4f}')
    state['reasoned'] = True
    save_state(state)


def run_final_rounds(weight_model, reason_model, state):
    """Train the student: Cox loss on reasoning-model risk sets plus MSE to the teacher."""
    df = pd.read_csv(f'{CSV_FOLDER}/gene/{CANCER}.csv')
    kf = KFold(n_splits=5, random_state=43, shuffle=True).split(np.arange(df.shape[0]))
    trn_idx, val_idx = next(kf)
    test = df.loc[val_idx, :].reset_index(drop=True)
    test_dataset = Cancer_fold(test, GENE_FOLDER, CANCER)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
    x_test, ytime, ystatus = norm_data(test_loader)

    start = time.time()
    round_idx = len(state['cidx'])
    location = pd.read_csv(f'{CSV_FOLDER}/location/{CANCER}_gene5.csv')['pos'].values
    while round_idx < TARGET_ROUNDS and (time.time() - start) < TIME_BUDGET_SEC:
        print(f'[student-KDKA] ROUND {round_idx}')
        setup_seed(SEED + round_idx)
        model = DAPLModel()
        train_se = df.loc[trn_idx.tolist(), :].reset_index(drop=True)
        train_dataset = Cancer_fold(train_se, GENE_FOLDER, CANCER)
        train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)
        bic = 0
        for epoch in range(30):
            # model1 = reasoning model, model2 = student, model3 = teacher
            do_pair_learning_mix(reason_model, model, weight_model, loader=train_loader,
                                  lr_inner=1e-4, reg_scale=0.1, location=location)
            CI, _ = do_final_eval(model, x_test, ytime, ystatus)
            if CI > bic:
                bic = CI
                if bic > state['best_ic25']:
                    state['best_ic25'] = bic
                    torch.save(model.state_dict(), f'{OUT_FOLDER}/final_kdka/{CANCER}.pth')
        state['cidx'].append(bic)
        save_state(state)
        print(f'[student-KDKA] round {round_idx} C-index: {bic:.4f}')
        round_idx += 1

    if round_idx >= TARGET_ROUNDS:
        av = sum(state['cidx']) / len(state['cidx'])
        var = np.var(state['cidx'])
        print(f'FINAL KDKA: {CANCER} mean C-index over {TARGET_ROUNDS} rounds = {av:.4f} (var={var:.5f})')
        print('DONE')
    else:
        print(f'[checkpoint] {round_idx}/{TARGET_ROUNDS} rounds done. Run again to continue.')


if __name__ == '__main__':
    os.makedirs(f'{OUT_FOLDER}/distill', exist_ok=True)
    os.makedirs(f'{OUT_FOLDER}/reason', exist_ok=True)
    os.makedirs(f'{OUT_FOLDER}/final_kdka', exist_ok=True)

    state = load_state()
    weight_model = WeightLayer(DIM)
    run_distillation(weight_model, state)

    location = pd.read_csv(f'{CSV_FOLDER}/location/{CANCER}_gene5.csv')['pos'].values
    reason_model = WeightLayer(len(location))
    run_reasoning(reason_model, location, state)

    run_final_rounds(weight_model, reason_model, state)
