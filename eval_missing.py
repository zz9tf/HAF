import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from dataset import MODALITIES, HancockDataset
from model import HAF
from train import device, evaluate, make_splits, seed_all


def load_model(path):
    state = torch.load(path, map_location=device)
    model = HAF(MODALITIES).to(device)
    for k, v in state.items():
        parts = k.split('.')
        if parts[0] == 'transfer_layer' and parts[2] == 'weight' and parts[1] not in model.transfer_layer:
            model.transfer_layer[parts[1]] = model.new_transfer_layer(v.shape[1])
    model.load_state_dict(state)
    return model


def main(args):
    seed_all(args.seed)
    dataset = HancockDataset(args.csv_path, args.data_root)
    splits = make_splits(dataset, args.k, args.seed)
    rows = []
    for p in args.drop_prob:
        for fold, (_, _, te) in enumerate(splits):
            model = load_model(f'{args.results_dir}/s_{fold}_checkpoint.pt')
            auc, acc, _ = evaluate(model, DataLoader(Subset(dataset, te), batch_size=1), drop_prob=p)
            rows.append(dict(drop_prob=p, fold=fold, test_auc=auc, test_acc=acc))
        df = pd.DataFrame(rows)
        d = df[df.drop_prob == p]
        print(f'drop_prob {p}: test AUC {d.test_auc.mean():.4f} ± {d.test_auc.std(ddof=0):.4f}, '
              f'test ACC {d.test_acc.mean():.4f} ± {d.test_acc.std(ddof=0):.4f}')
    pd.DataFrame(rows).to_csv(f'{args.results_dir}/missing_modality.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True, help='directory of per-patient integrated h5 files')
    ap.add_argument('--csv_path', required=True, help='patient labels and h5 paths')
    ap.add_argument('--results_dir', required=True, help='directory with the trained fold checkpoints')
    ap.add_argument('--seed', type=int, default=5678, help='seed used in training')
    ap.add_argument('--k', type=int, default=10, help='number of folds')
    ap.add_argument('--drop_prob', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
                    help='probability of dropping each modality at test time')
    main(ap.parse_args())
