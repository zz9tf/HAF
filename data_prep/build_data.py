import argparse
import os
import re

import h5py
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

SOURCES = {"clinical": "clinical", "pathological": "pathological", "blood": "blood",
           "tma_cell_density": "tma_cell_density", "icd_codes": "icd"}
BINARY = ["sex", "primarily_metastasis", "perinodal_invasion", "lymphovascular_invasion_L", "vascular_invasion_V",
          "perineural_invasion_Pn", "carcinoma_in_situ"]
NOMINAL = ["smoking_status", "primary_tumor_site", "grading", "hpv_association_p16", "resection_status",
           "resection_status_carcinoma_in_situ", "histologic_type"]
DISCRETE = ["age_at_initial_diagnosis", "number_of_positive_lymph_nodes", "infiltration_depth_in_mm"]
ORDINAL = ["pT_stage", "pN_stage"]
MARKERS = ["cd163", "cd3", "cd56", "cd68", "cd8", "he", "mhc1", "pdl1"]
SITES = ["WSI_PrimaryTumor_Larynx", "WSI_PrimaryTumor_OralCavity", "WSI_PrimaryTumor_Oropharynx_Part1",
         "WSI_PrimaryTumor_Oropharynx_Part2"]


def build_tabular(a):
    src, df = {}, None
    for f, s in SOURCES.items():
        d = pd.read_csv(f"{a.tabular}/{f}.csv", dtype={"patient_id": str})
        src.update({c: s for c in d.columns if c != "patient_id"})
        df = d if df is None else df.merge(d, on="patient_id", how="left")
    pick = lambda names: [c for c in df.columns if c in names]
    cat = pick(BINARY) + pick(NOMINAL)
    num = pick(DISCRETE) + [c for s in ("blood", "tma_cell_density") for c in df.columns if src.get(c) == s] + pick(ORDINAL)
    enc = [c for c in df.columns if src.get(c) == "icd"]
    ct = ColumnTransformer([
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))]), cat),
        ("n", Pipeline([("i", SimpleImputer(strategy="mean")), ("s", MinMaxScaler())]), num),
        ("e", SimpleImputer(strategy="most_frequent"), enc)])
    X = ct.fit_transform(df.drop(columns="patient_id")).astype(np.float32)
    n_cat = [len(c) for c in ct.named_transformers_["c"]["o"].categories_]
    col_src = np.array([src[c] for c, k in zip(cat, n_cat) for _ in range(k)] + [src[c] for c in num + enc])
    ids = df["patient_id"].astype(int).values
    return {s: dict(zip(ids, X[:, col_src == s])) for s in SOURCES.values()}


def load_tma(a):
    tma = {}
    for m in MARKERS:
        z = np.load(f"{a.tma}/tma_uni_tile_1024_{m.upper()}.npz")
        tiles = {}
        for k in z.files:
            tiles.setdefault(int(re.search(r"patient(\d+)", k).group(1)), []).append(z[k])
        tma[m] = {p: np.array(v, dtype=np.float32) for p, v in tiles.items()}
    return tma


def select(a, tma):
    for site in SITES:
        for fn in sorted(os.listdir(f"{a.wsi}/{site}/h5_files")):
            m = re.fullmatch(r"PrimaryTumor_HE_(\d+)\.h5", fn)
            if m and any(int(m.group(1)) in tma[k] for k in MARKERS):
                yield int(m.group(1)), site, fn


def write_h5(a, tab, tma, pid, site, fn):
    os.makedirs(f"{a.out}/{site}/integrated_h5_files", exist_ok=True)
    with h5py.File(f"{a.wsi}/{site}/h5_files/{fn}", "r") as src, \
            h5py.File(f"{a.out}/{site}/integrated_h5_files/{fn}", "w") as f:
        f.create_dataset("wsi/features", data=src["features"][:], compression="gzip")
        for k in MARKERS:
            if pid in tma[k]:
                f.create_dataset(f"tma/{k}/features", data=tma[k][pid], compression="gzip")
        for s in tab:
            f.create_dataset(f"{s}/val", data=tab[s][pid], compression="gzip")


def main(a):
    tab, tma = build_tabular(a), load_tma(a)
    target = pd.read_csv(a.target, dtype={"patient_id": str})
    label = dict(zip(target["patient_id"].astype(int), target["survival_status"]))
    rows = []
    for pid, site, fn in select(a, tma):
        write_h5(a, tab, tma, pid, site, fn)
        rows.append((pid, f"patient_{pid:03d}", label[pid], f"{site}/integrated_h5_files/{fn}"))
    pd.DataFrame(rows, columns=["patient_id", "case_id", "label", "h5_file_path"]).sort_values(
        "patient_id").to_csv(f"{a.out}/survival_dataset.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabular", required=True, help="HANCOCK tabular features (clinical, pathological, blood, "
                                                     "TMA cell density, ICD codes)")
    ap.add_argument("--wsi", required=True, help="primary-tumor WSI UNI patch features, one directory per site")
    ap.add_argument("--tma", required=True, help="TMA core UNI tile features, one archive per stain")
    ap.add_argument("--target", required=True, help="patient outcome table with survival status")
    ap.add_argument("--out", default="data")
    main(ap.parse_args())
