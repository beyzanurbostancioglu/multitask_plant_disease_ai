"""
Faz 4 & Faz 5: Hiyerarşik Görev Koşullandırma + GrabCut/HSV Lezyon Füzyonu (Meta-Model)
ve Bağımsız Final Test Değerlendirmesi.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from class_map import DISEASE_KEYS, PLANTS, SEVERITY_TR, disease_name_tr
from dataset import LeafDataset
from model import HLA_MultiTaskNet, MultiTaskNet, decode_severity
from severity import estimate_ratio


def _compute_single_ratio(img_path):
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return 0.0
    ratio, _, _, _ = estimate_ratio(bgr)
    return float(ratio)


def extract_features(ckpt_path, csv_path, cache_path, workers=4):
    """Derin model olasılıklarını ve GrabCut+HSV lezyon oranını çıkarır (önbellekli)."""
    if cache_path.exists():
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    ordinal = ck.get("ordinal", False)
    arch = ck.get("arch", "base")
    NetCls = HLA_MultiTaskNet if arch == "hla" else MultiTaskNet

    model = NetCls(ck["backbone"], pretrained=False, ordinal=ordinal).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    ds = LeafDataset(csv_path, ck["img"], False)
    dl = DataLoader(ds, 64, shuffle=False, num_workers=workers)

    probs_p, probs_d, probs_s, preds_s, targets = [], [], [], [], []
    with torch.no_grad():
        for x, y in tqdm(dl, desc=f"Derin öznitelik ({Path(csv_path).stem})"):
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                op, od, os_ = model(x.to(dev))
            probs_p.append(F.softmax(op.float(), dim=1).cpu().numpy())
            probs_d.append(F.softmax(od.float(), dim=1).cpu().numpy())
            if ordinal:
                p_gt = torch.sigmoid(os_.float()).cpu().numpy()
                p0 = 1.0 - p_gt[:, 0:1]
                p1 = np.clip(p_gt[:, 0:1] - p_gt[:, 1:2], 0.0, 1.0)
                p2 = p_gt[:, 1:2]
                probs_s.append(np.hstack([p0, p1, p2]))
            else:
                probs_s.append(F.softmax(os_.float(), dim=1).cpu().numpy())
            preds_s.append(decode_severity(os_, ordinal=ordinal).cpu().numpy())
            targets.append(y.numpy())

    probs_p = np.vstack(probs_p)
    probs_d = np.vstack(probs_d)
    probs_s = np.vstack(probs_s)
    preds_s = np.concatenate(preds_s)
    targets = np.vstack(targets)

    # GrabCut + HSV lezyon oranları (paralel CPU)
    paths = ds.df["path"].tolist()
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        ratios = list(tqdm(ex.map(_compute_single_ratio, paths, chunksize=32),
                           total=len(paths), desc=f"GrabCut+HSV ({Path(csv_path).stem})"))
    ratios = np.array(ratios, dtype=np.float32).reshape(-1, 1)

    out_dict = dict(
        probs_p=probs_p,
        probs_d=probs_d,
        probs_s=probs_s,
        preds_s=preds_s,
        ratios=ratios,
        targets=targets,
    )
    np.savez_compressed(cache_path, **out_dict)
    return out_dict


def build_meta_X(d):
    """Hiyerarşik birleşik öznitelik matrisi: [P(plant), P(disease), P(severity), ratio, log_ratio]"""
    r = d["ratios"]
    log_r = np.log1p(np.maximum(0.0, r))
    # Hastalık bazlı beklenen şiddet etkileşimi için olasılıklar + fiziksel alan oranı
    return np.hstack([d["probs_p"], d["probs_d"], d["probs_s"], r / 100.0, log_r / 5.0])


def compute_all_metrics(targets, pred_p, pred_d, pred_s, split_name):
    hs = targets[:, 2] >= 0
    ok = (pred_p == targets[:, 0]) & (pred_d == targets[:, 1]) & np.where(hs, pred_s == targets[:, 2], True)
    return dict(
        split=split_name,
        n_samples=int(len(targets)),
        acc_plant=float((pred_p == targets[:, 0]).mean()),
        acc_disease=float((pred_d == targets[:, 1]).mean()),
        acc_severity=float((pred_s[hs] == targets[hs, 2]).mean()),
        pdsa=float(ok.mean()),
        macro_f1_plant=float(f1_score(targets[:, 0], pred_p, average="macro")),
        macro_f1_disease=float(f1_score(targets[:, 1], pred_d, average="macro")),
        macro_f1_severity=float(f1_score(targets[hs, 2], pred_s[hs], average="macro")),
        balanced_acc_plant=float(balanced_accuracy_score(targets[:, 0], pred_p)),
        balanced_acc_disease=float(balanced_accuracy_score(targets[:, 1], pred_d)),
        balanced_acc_severity=float(balanced_accuracy_score(targets[hs, 2], pred_s[hs])),
    )


def save_full_report(out_dir, targets, pred_p, pred_d, pred_s, split_name):
    out_dir.mkdir(parents=True, exist_ok=True)
    res = compute_all_metrics(targets, pred_p, pred_d, pred_s, split_name)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    hs = targets[:, 2] >= 0
    sev_names = [SEVERITY_TR[i] for i in range(3)]
    dis_names = [disease_name_tr(k) for k in DISEASE_KEYS]
    plant_names = [p for p in PLANTS]

    for y_true, y_pred, names, fname in [
        (targets[:, 1], pred_d, dis_names, "per_class_disease.csv"),
        (targets[hs, 2], pred_s[hs], sev_names, "per_class_severity.csv"),
    ]:
        present = sorted(set(y_true))
        prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
        pd.DataFrame({
            "class_id": present,
            "class_name": [names[i] for i in present],
            "support": sup,
            "recall": np.round(rec, 4),
            "precision": np.round(prec, 4),
            "f1_score": np.round(f1, 4),
        }).to_csv(out_dir / fname, index=False)

    present = sorted(set(targets[:, 1]))
    (out_dir / "report_disease.txt").write_text(
        classification_report(targets[:, 1], pred_d, labels=present,
                              target_names=[dis_names[i] for i in present], zero_division=0)
    )

    for y_true, y_pred, names, stem, title in [
        (targets[hs, 2], pred_s[hs], sev_names, "cm_severity", f"Şiddet ({split_name})"),
        (targets[:, 0], pred_p, plant_names, "cm_plant", f"Bitki Türü ({split_name})"),
        (targets[:, 1], pred_d, dis_names, "cm_disease", f"Hastalık ({split_name})"),
    ]:
        cm_norm = confusion_matrix(y_true, y_pred, labels=range(len(names)), normalize="true")
        cm_raw = confusion_matrix(y_true, y_pred, labels=range(len(names)))
        pd.DataFrame(cm_raw, index=names, columns=names).to_csv(out_dir / f"{stem}.csv")
        n = len(names); s = max(6, n * 0.35)
        fig, ax = plt.subplots(figsize=(s, s))
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=90, fontsize=6 if n > 12 else 9)
        ax.set_yticklabels(names, fontsize=6 if n > 12 else 9)
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(title)
        fig.tight_layout(); fig.savefig(out_dir / f"{stem}.png", dpi=150); plt.close(fig)

    return res


def main():
    ckpt_path = "runs/exp1_multitask_focal_weighted/best.pt"
    out_root = Path("runs/exp7_hierarchical_fusion_final")
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Val kümesi özniteliklerini çıkar
    val_d = extract_features(ckpt_path, "data_clean/val.csv", out_root / "cache_val.npz", workers=4)
    y_val = val_d["targets"]
    hs_val = y_val[:, 2] >= 0

    X_val = build_meta_X(val_d)[hs_val]
    y_sev_val = y_val[hs_val, 2]

    # 2. Val kümesi üzerinde 5-Fold CV ile en iyi düzenlileştirme (C) katsayısını seç
    best_c, best_oof_f1, best_oof_preds = 1.0, -1.0, None
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for C in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
        oof = np.zeros_like(y_sev_val)
        for tr_idx, va_idx in skf.split(X_val, y_sev_val):
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_val[tr_idx])
            X_va_s = scaler.transform(X_val[va_idx])
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=42)
            clf.fit(X_tr_s, y_sev_val[tr_idx])
            oof[va_idx] = clf.predict(X_va_s)
        f1 = f1_score(y_sev_val, oof, average="macro")
        if f1 > best_oof_f1:
            best_oof_f1, best_c, best_oof_preds = f1, C, oof

    # Val kümesi karşılaştırması (Baseline vs Hierarchical Fusion)
    base_val_metrics = compute_all_metrics(
        y_val, val_d["probs_p"].argmax(1), val_d["probs_d"].argmax(1), val_d["preds_s"], "val_base"
    )
    fused_val_s = val_d["preds_s"].copy()
    fused_val_s[hs_val] = best_oof_preds
    fused_val_metrics = compute_all_metrics(
        y_val, val_d["probs_p"].argmax(1), val_d["probs_d"].argmax(1), fused_val_s, "val_fused"
    )

    print("\n--- VAL KÜMESİ KARŞILAŞTIRMASI (5-Fold OOF) ---")
    print(f"Baseline (exp1)  -> Şiddet Macro-F1: {base_val_metrics['macro_f1_severity']:.4f} | PDSA: {base_val_metrics['pdsa']:.4f}")
    print(f"Hiyerarşik Füzyon-> Şiddet Macro-F1: {fused_val_metrics['macro_f1_severity']:.4f} | PDSA: {fused_val_metrics['pdsa']:.4f} (C={best_c})")

    use_fusion = fused_val_metrics["pdsa"] >= base_val_metrics["pdsa"]
    print(f"\nSeçilen Nihai Strateji: {'Hiyerarşik Füzyon (exp7)' if use_fusion else 'Saf Çok Görevli Model (exp1)'}")

    # Val kümesinin tamamıyla final meta-sınıflandırıcıyı eğit
    final_scaler = StandardScaler()
    X_val_scaled = final_scaler.fit_transform(X_val)
    final_clf = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)
    final_clf.fit(X_val_scaled, y_sev_val)
    joblib.dump({"scaler": final_scaler, "clf": final_clf, "use_fusion": use_fusion}, out_root / "meta_model.joblib")

    # 3. KİLİTLİ BAĞIMSIZ TEST KÜMESİNİ (data_clean/test.csv) İLK VE SON KEZ AÇ
    print("\n--- BAĞIMSIZ FİNAL TEST KÜMESİ (data_clean/test.csv) DEĞERLENDİRİLİYOR ---")
    test_d = extract_features(ckpt_path, "data_clean/test.csv", out_root / "cache_test.npz", workers=4)
    y_test = test_d["targets"]
    hs_test = y_test[:, 2] >= 0

    pred_p_test = test_d["probs_p"].argmax(1)
    pred_d_test = test_d["probs_d"].argmax(1)
    pred_s_base_test = test_d["preds_s"]

    # Saf exp1 test raporu
    res_base_test = save_full_report(
        out_root / "test_exp1_baseline", y_test, pred_p_test, pred_d_test, pred_s_base_test, "test_baseline"
    )

    # Hiyerarşik Füzyon (exp7) test raporu
    X_test = build_meta_X(test_d)[hs_test]
    pred_s_fused_test = pred_s_base_test.copy()
    pred_s_fused_test[hs_test] = final_clf.predict(final_scaler.transform(X_test))

    res_fused_test = save_full_report(
        out_root / "test_exp7_hierarchical_fusion", y_test, pred_p_test, pred_d_test, pred_s_fused_test, "test_hierarchical_fusion"
    )

    print("\n=== FİNAL TEST SONUÇLARI (exp1 Baseline) ===")
    print(json.dumps(res_base_test, indent=2, ensure_ascii=False))
    print("\n=== FİNAL TEST SONUÇLARI (exp7 Hiyerarşik Bağlam + GrabCut/HSV Füzyon) ===")
    print(json.dumps(res_fused_test, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()