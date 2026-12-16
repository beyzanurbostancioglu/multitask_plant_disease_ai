import argparse, json
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from class_map import PLANTS, DISEASE_KEYS, SEVERITY_TR, disease_name_tr
from dataset import LeafDataset
from model import HLA_MultiTaskNet, MultiTaskNet, decode_severity


def cm_plot(y, p, names, path, title):
    cm_norm = confusion_matrix(y, p, labels=range(len(names)), normalize="true")
    cm_raw = confusion_matrix(y, p, labels=range(len(names)))
    pd.DataFrame(cm_raw, index=names, columns=names).to_csv(path.with_suffix(".csv"))

    n = len(names); s = max(6, n * 0.35)
    fig, ax = plt.subplots(figsize=(s, s))
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=90, fontsize=6 if n > 12 else 9)
    ax.set_yticklabels(names, fontsize=6 if n > 12 else 9)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def save_per_class_recall(y, p, names, out_csv):
    present = sorted(set(y))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y, p, labels=present, zero_division=0
    )
    df = pd.DataFrame({
        "class_id": present,
        "class_name": [names[i] for i in present],
        "support": sup,
        "recall": np.round(rec, 4),
        "precision": np.round(prec, 4),
        "f1_score": np.round(f1, 4),
    })
    df.to_csv(out_csv, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/baseline_clean/best.pt")
    ap.add_argument("--data", default="data_clean")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    ordinal = ck.get("ordinal", False)
    arch = ck.get("arch", "base")
    NetCls = HLA_MultiTaskNet if arch == "hla" else MultiTaskNet

    model = NetCls(ck["backbone"], pretrained=False, ordinal=ordinal).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    dl = DataLoader(LeafDataset(f"{a.data}/{a.split}.csv", ck["img"], False), 64,
                    num_workers=a.workers)
    P, Y = [[], [], []], []
    with torch.no_grad():
        for x, y in dl:
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                op, od, os_ = model(x.to(dev))
            P[0].append(op.argmax(1).cpu())
            P[1].append(od.argmax(1).cpu())
            P[2].append(decode_severity(os_, ordinal=ordinal).cpu())
            Y.append(y)

    P = [torch.cat(p).numpy() for p in P]
    Y = torch.cat(Y).numpy()
    hs = Y[:, 2] >= 0

    ok_strict = (P[0][hs] == Y[hs, 0]) & (P[1][hs] == Y[hs, 1]) & (P[2][hs] == Y[hs, 2])
    ok_legacy_imputed = (P[0] == Y[:, 0]) & (P[1] == Y[:, 1]) & np.where(hs, P[2] == Y[:, 2], True)

    res = dict(
        split=a.split,
        n_samples=int(len(Y)),
        n_severity_labeled=int(hs.sum()),
        n_severity_unlabeled=int((~hs).sum()),
        acc_plant=float((P[0] == Y[:, 0]).mean()),
        acc_disease=float((P[1] == Y[:, 1]).mean()),
        acc_severity=float((P[2][hs] == Y[hs, 2]).mean()),
        pdsa=float(ok_strict.mean()),
        pdsa_legacy_imputed=float(ok_legacy_imputed.mean()),
        macro_f1_plant=float(f1_score(Y[:, 0], P[0], average="macro")),
        macro_f1_disease=float(f1_score(Y[:, 1], P[1], average="macro")),
        macro_f1_severity=float(f1_score(Y[hs, 2], P[2][hs], average="macro")),
        balanced_acc_plant=float(balanced_accuracy_score(Y[:, 0], P[0])),
        balanced_acc_disease=float(balanced_accuracy_score(Y[:, 1], P[1])),
        balanced_acc_severity=float(balanced_accuracy_score(Y[hs, 2], P[2][hs])),
    )

    out = Path(a.ckpt).parent / f"eval_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))

    sev_names = [SEVERITY_TR[i] for i in range(3)]
    dis_names = [disease_name_tr(k) for k in DISEASE_KEYS]
    plant_names = [p for p in PLANTS]

    save_per_class_recall(Y[:, 1], P[1], dis_names, out / "per_class_disease.csv")
    save_per_class_recall(Y[hs, 2], P[2][hs], sev_names, out / "per_class_severity.csv")

    present = sorted(set(Y[:, 1]))
    (out / "report_disease.txt").write_text(classification_report(
        Y[:, 1], P[1], labels=present, target_names=[dis_names[i] for i in present],
        zero_division=0))

    cm_plot(Y[hs, 2], P[2][hs], sev_names, out / "cm_severity.png", f"Şiddet ({a.split})")
    cm_plot(Y[:, 0], P[0], plant_names, out / "cm_plant.png", f"Bitki Türü ({a.split})")
    cm_plot(Y[:, 1], P[1], dis_names, out / "cm_disease.png", f"Hastalık ({a.split})")
    print("Tüm raporlar ve matrisler kaydedildi:", out)


if __name__ == "__main__":
    main()