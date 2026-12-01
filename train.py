import argparse
import csv
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchmetrics.classification import AUROC

from dataset import MODALITIES, HancockDataset
from model import HAF

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_splits(dataset, k, seed):
    labels = np.array([dataset.labels[c] for c in dataset.case_ids])
    splits = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(labels)), labels):
        te = np.sort(te)
        va, te2 = next(StratifiedKFold(2, shuffle=True, random_state=seed).split(te, labels[te]))
        splits.append((tr, te[va], te[te2]))
    return splits


def train_loader(dataset, idx, seed):
    y = np.array([dataset.labels[dataset.case_ids[i]] for i in idx])
    counts = {l: (y == l).sum() for l in set(y)}
    w = torch.DoubleTensor([len(y) / counts[l] for l in y])
    sampler = WeightedRandomSampler(w, len(w), generator=torch.Generator().manual_seed(seed))
    return DataLoader(Subset(dataset, idx), batch_size=1, sampler=sampler)


def to_device(x, y):
    return {k: v.to(device) for k, v in x.items()}, y.to(device)


def evaluate(model, loader, drop_prob=None):
    model.eval()
    probs, labels, loss = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = to_device(x, y)
            logits, losses = model(x, y, drop_prob=drop_prob)
            loss += float(model.loss(logits, y, losses).item())
            probs.append(torch.softmax(logits, 1))
            labels.append(y)
    probs, labels = torch.cat(probs), torch.cat(labels)
    auc = float(AUROC(task='binary').to(probs.device)(probs[:, 1], labels.long()).item())
    acc = (probs.argmax(1) == labels).sum().item() / len(labels)
    return auc, acc, loss / len(loader)


def train_epoch(model, loader, optimizer, group_size):
    model.train()
    total, n, log = 0, 0, 0.0
    for i, (x, y) in enumerate(loader):
        x, y = to_device(x, y)
        logits, losses = model(x, y)
        loss = model.loss(logits, y, losses)
        total += loss
        log += float(loss.item())
        n += 1
        if n == group_size or i == len(loader) - 1:
            total = (total + model.alignment_loss()) / n
            total.backward()
            optimizer.step()
            optimizer.zero_grad()
            total, n = 0, 0
    return log / len(loader)


def train_fold(args, dataset, fold, split):
    tr, va, te = split
    names = lambda idx: [dataset.case_ids[i] for i in idx]
    pd.DataFrame({'train': pd.Series(names(tr)), 'val': pd.Series(names(va)), 'test': pd.Series(names(te))}) \
        .to_csv(f'{args.results_dir}/splits_{fold}.csv', index=False)

    model = HAF(MODALITIES).to(device)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr,
                                 weight_decay=args.reg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=15, factor=0.5)
    train_dl = train_loader(dataset, tr, args.seed)
    val_dl = DataLoader(Subset(dataset, va), batch_size=1)
    test_dl = DataLoader(Subset(dataset, te), batch_size=1)
    ckpt = f'{args.results_dir}/s_{fold}_checkpoint.pt'

    log = open(f'{args.results_dir}/fold_{fold}_log.csv', 'w', newline='')
    writer = csv.writer(log)
    writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_auc', 'lr'])
    best, bad = np.inf, 0
    for epoch in range(args.max_epochs):
        train_loss = train_epoch(model, train_dl, optimizer, args.batch_size)
        val_auc, _, val_loss = evaluate(model, val_dl)
        writer.writerow([epoch, train_loss, val_loss, val_auc, optimizer.param_groups[0]['lr']])
        log.flush()
        stop = False
        if val_loss <= best:
            best, bad = val_loss, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            stop = bad >= args.patience and epoch > args.stop_epoch
        scheduler.step(val_loss)
        if stop:
            break
    log.close()

    model.load_state_dict(torch.load(ckpt))
    val_auc, val_acc, _ = evaluate(model, val_dl)
    test_auc, test_acc, _ = evaluate(model, test_dl)
    return test_auc, val_auc, test_acc, val_acc


def main(args):
    seed_all(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)
    dataset = HancockDataset(args.csv_path, args.data_root)
    splits = make_splits(dataset, args.k, args.seed)
    rows = []
    for fold in range(args.k):
        test_auc, val_auc, test_acc, val_acc = train_fold(args, dataset, fold, splits[fold])
        rows.append(dict(fold=fold, test_auc=test_auc, val_auc=val_auc, test_acc=test_acc, val_acc=val_acc))
        print(f'fold {fold}: test AUC {test_auc:.4f}, test ACC {test_acc:.4f}')
    df = pd.DataFrame(rows)
    df.to_csv(f'{args.results_dir}/summary.csv', index=False)
    print(f'test AUC {df.test_auc.mean():.4f} ± {df.test_auc.std(ddof=0):.4f}, '
          f'test ACC {df.test_acc.mean():.4f} ± {df.test_acc.std(ddof=0):.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True, help='directory of per-patient integrated h5 files')
    ap.add_argument('--csv_path', required=True, help='patient labels and h5 paths')
    ap.add_argument('--results_dir', default='results')
    ap.add_argument('--seed', type=int, default=5678)
    ap.add_argument('--k', type=int, default=10, help='number of folds')
    ap.add_argument('--max_epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--reg', type=float, default=1e-5, help='weight decay')
    ap.add_argument('--batch_size', type=int, default=64, help='patients per optimisation step')
    ap.add_argument('--patience', type=int, default=25, help='early-stopping patience in epochs')
    ap.add_argument('--stop_epoch', type=int, default=10, help='earliest epoch for early stopping')
    main(ap.parse_args())
