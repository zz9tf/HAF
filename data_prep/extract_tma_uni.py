import argparse
import os
import re

import numpy as np
import timm
import torch
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform


def main(a):
    model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True,
                              num_classes=0).eval().to(a.device)
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    os.makedirs(a.out, exist_ok=True)
    for sub in sorted(os.listdir(a.cores)):
        d = os.path.join(a.cores, sub)
        if not os.path.isdir(d):
            continue
        pngs = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
        if not pngs:
            continue
        feats = {}
        with torch.inference_mode():
            for i in range(0, len(pngs), a.batch_size):
                names = pngs[i:i + a.batch_size]
                x = torch.stack([transform(Image.open(os.path.join(d, f)).convert("RGB")) for f in names])
                for f, e in zip(names, model(x.to(a.device)).cpu().numpy()):
                    feats[os.path.splitext(f)[0]] = e.astype(np.float32)
        marker = re.search(r"(CD\d+|MHC1|PDL1|HE)", sub)
        np.savez_compressed(f"{a.out}/tma_uni_tile_1024_{marker.group(1) if marker else sub}.npz", **feats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", required=True, help="tumor-center TMA core images, one folder per stain")
    ap.add_argument("--out", default="tma_features")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=32)
    main(ap.parse_args())
