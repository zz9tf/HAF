import random

import torch
import torch.nn as nn
import torch.nn.functional as F

MIL_CHANNELS = ['wsi=features', 'tma=features']


class GatedAttention(nn.Module):
    def __init__(self, L, D, dropout):
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(L, D), nn.Tanh(), nn.Dropout(0.25))
        self.attention_b = nn.Sequential(nn.Linear(L, D), nn.Sigmoid(), nn.Dropout(0.25))
        self.attention_c = nn.Linear(D, 1)

    def forward(self, x):
        return self.attention_c(self.attention_a(x).mul(self.attention_b(x))), x


class HAF(nn.Module):
    def __init__(self, modalities, input_dim=1024, hidden=(64, 32), output_dim=128, dropout=0.25, n_classes=2,
                 base_weight=0.9, inst_number=8, alignment_layer_num=2, lambda1=0.1, tau1=1.0, tau2=1.0):
        super().__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.modalities = sorted(modalities)
        self.output_dim = output_dim
        self.n_classes = n_classes
        self.base_weight = base_weight
        self.inst_number = inst_number
        self.lambda1, self.tau1, self.tau2 = lambda1, tau1, tau2
        self.ce = nn.CrossEntropyLoss()

        self.attention_net = nn.ModuleDict()
        self.transfer_layer = nn.ModuleDict()
        self.classifiers = nn.ModuleDict()
        self.instance_classifiers = nn.ModuleDict()
        for ch in MIL_CHANNELS:
            self.attention_net[ch] = nn.Sequential(nn.Linear(input_dim, hidden[0]), nn.ReLU(), nn.Dropout(dropout),
                                                   GatedAttention(hidden[0], hidden[1], dropout))
            self.transfer_layer[ch] = self.new_transfer_layer(hidden[0])
            self.classifiers[ch] = nn.Linear(output_dim, n_classes)
            self.instance_classifiers[ch] = nn.ModuleList([nn.Linear(hidden[0], 2)])
        self.fusion_prediction = nn.Sequential(nn.Linear(output_dim * len(self.modalities), hidden[0]),
                                               nn.Linear(hidden[0], n_classes))
        self.alignment_layers = nn.ModuleDict({
            ch: nn.Sequential(*[nn.Linear(output_dim, output_dim) for _ in range(alignment_layer_num)])
            for ch in self.modalities})
        self.alignment_features = []

    def new_transfer_layer(self, in_dim):
        return nn.Linear(in_dim, self.output_dim).to(self.device)

    def inst_loss(self, A, h, classifier, positive):
        k = min(self.inst_number, A.shape[-1])
        top_p = torch.index_select(h, 0, torch.topk(A, k)[1][-1])
        if positive:
            top_n = torch.index_select(h, 0, torch.topk(-A, k, dim=1)[1][-1])
            x = torch.cat([top_p, top_n])
            y = torch.cat([torch.ones(k, device=h.device), torch.zeros(k, device=h.device)]).long()
        else:
            x, y = top_p, torch.zeros(k, device=h.device).long()
        return self.ce(classifier(x), y)

    def mil_forward(self, ch, h, label):
        A, h = self.attention_net[ch](h)
        A = F.softmax(A.T, dim=1)
        M = self.transfer_layer[ch](A @ h)
        logits = self.classifiers[ch](M)
        positive = F.one_hot(label, self.n_classes).squeeze()[0].item() == 1
        inst = self.inst_loss(A, h, self.instance_classifiers[ch][0], positive) / len(self.instance_classifiers)
        clam = self.ce(logits, label) * self.base_weight + inst * (1 - self.base_weight)
        return M, {f'{ch}_total_inst_loss': inst, f'{ch}_clam_loss': clam}

    def split_inputs(self, x):
        out = {}
        tma = [v.squeeze(0) for k, v in x.items() if k.startswith('tma=')]
        if tma:
            out['tma=features'] = torch.cat(tma)
        for k, v in x.items():
            if not k.startswith('tma='):
                out[k] = v.squeeze(0)
        return out

    def forward(self, x, label, drop_prob=None):
        x = self.split_inputs(x)
        losses, feats = {}, {}
        for ch in self.modalities:
            if ch in MIL_CHANNELS:
                M, l = self.mil_forward(ch, x[ch], label)
                losses.update(l)
                feats[ch] = M.detach()
            else:
                if ch not in self.transfer_layer:
                    self.transfer_layer[ch] = self.new_transfer_layer(x[ch].shape[1])
                feats[ch] = self.transfer_layer[ch](x[ch])
        feats = {ch: self.alignment_layers[ch](feats[ch]) for ch in self.modalities}
        self.alignment_features.append(feats)

        if self.training:
            drop = random.sample(self.modalities, random.randint(1, len(self.modalities) - 1))
            h = torch.cat([torch.zeros_like(feats[m]) if m in drop else feats[m] for m in self.modalities], dim=1)
            losses['random_partial_loss'] = self.ce(self.fusion_prediction(h.detach()), label)

        if not self.training and drop_prob is not None:
            h = torch.cat([torch.zeros_like(feats[m]) if torch.rand(1) < drop_prob else feats[m]
                           for m in self.modalities], dim=1)
        else:
            h = torch.cat([feats[m] for m in self.modalities], dim=1)
        logits = self.fusion_prediction(h.detach())
        return logits, losses

    def loss(self, logits, label, losses):
        base = self.ce(logits, label)
        total = 0.0
        for k in sorted(losses):
            total += losses[k]
        if 'random_partial_loss' in losses:
            total += torch.clamp(base - losses['random_partial_loss'], min=0.0)
        return base + total

    def alignment_loss(self):
        X = torch.stack([torch.stack([f[m] for m in self.modalities], dim=-1).squeeze(0)
                         for f in self.alignment_features])
        self.alignment_features = []
        X = X / (torch.norm(X, p=2, dim=1, keepdim=True) + 1e-8)
        U, S, _ = torch.linalg.svd(X)
        loss1 = F.cross_entropy(S / self.tau1, torch.zeros(S.shape[0], device=S.device).long())
        U1 = U[:, :, 0]
        loss2 = F.cross_entropy(U1 @ U1.T / self.tau2, torch.arange(U1.shape[0], device=U1.device))
        return loss1 + self.lambda1 * loss2
