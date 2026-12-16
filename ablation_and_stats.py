import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from class_map import SEVERITY_TR
from model import MultiTaskNet


def load_cache(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def eval_predictions(targets, pred_p, pred_d, pred_s):
    hs = targets[:, 2] >= 0
    ok_strict = (pred_p[hs] == targets[hs, 0]) & (pred_d[hs] == targets[hs, 1]) & (pred_s[hs] == targets[hs, 2])
    ok_legacy = (pred_p == targets[:, 0]) & (pred_d == targets[:, 1]) & np.where(hs, pred_s == targets[:, 2], True)
    return dict(
        n_total=int(len(targets)),
        n_sev_labeled=int(hs.sum()),
        n_sev_unlabeled=int((~hs).sum()),
        acc_severity=float((pred_s[hs] == targets[hs, 2]).mean()),
        macro_f1_severity=float(f1_score(targets[hs, 2], pred_s[hs], average="macro")),
        balanced_acc_severity=float(balanced_accuracy_score(targets[hs, 2], pred_s[hs])),
        pdsa_strict=float(ok_strict.mean()),
        pdsa_legacy_imputed=float(ok_legacy.mean()),
    )


def build_features(d, mode):
    r = d["ratios"]
    log_r = np.log1p(np.maximum(0.0, r))
    phys = np.hstack([r / 100.0, log_r / 5.0])
    ctx = np.hstack([d["probs_p"], d["probs_d"]])
    sev = d["probs_s"]

    if mode == "only_sev_probs":
        return sev
    elif mode == "sev_plus_context":
        return np.hstack([sev, ctx])
    elif mode == "sev_plus_phys":
        return np.hstack([sev, phys])
    elif mode == "full_hybrid":
        return np.hstack([ctx, sev, phys])
    raise ValueError(mode)


def mcnemar_test(y_true, pred_a, pred_b):
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return dict(b_base_only=b, c_hybrid_only=c, chi2_stat=0.0, p_value=1.0)
    stat = ((abs(b - c) - 1) ** 2) / (b + c)
    p_val = float(1.0 - chi2.cdf(stat, df=1))
    return dict(b_base_only=b, c_hybrid_only=c, chi2_stat=round(float(stat), 4), p_value=round(p_val, 6))


def bootstrap_ci(y_true, pred_base, pred_hyb, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs_acc, diffs_bal = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pb = pred_base[idx]
        ph = pred_hyb[idx]
        diffs_acc.append((ph == yt).mean() - (pb == yt).mean())
        diffs_bal.append(balanced_accuracy_score(yt, ph) - balanced_accuracy_score(yt, pb))
    return dict(
        acc_diff_mean=round(float(np.mean(diffs_acc)) * 100, 3),
        acc_diff_ci95=[round(float(np.percentile(diffs_acc, 2.5)) * 100, 3),
                       round(float(np.percentile(diffs_acc, 97.5)) * 100, 3)],
        bal_acc_diff_mean=round(float(np.mean(diffs_bal)) * 100, 3),
        bal_acc_diff_ci95=[round(float(np.percentile(diffs_bal, 2.5)) * 100, 3),
                           round(float(np.percentile(diffs_bal, 97.5)) * 100, 3)],
    )


def main():
    out_dir = Path("runs/exp7_hierarchical_fusion_final/statistical_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    val_d = load_cache("runs/exp7_hierarchical_fusion_final/cache_val.npz")
    test_d = load_cache("runs/exp7_hierarchical_fusion_final/cache_test.npz")

    y_val = val_d["targets"]
    y_test = test_d["targets"]
    hs_val = y_val[:, 2] >= 0
    hs_test = y_test[:, 2] >= 0

    pred_p_test = test_d["probs_p"].argmax(1)
    pred_d_test = test_d["probs_d"].argmax(1)
    pred_s_base_test = test_d["preds_s"]

    modes = [
        ("0_Base_Deep_Model (exp1)", None),
        ("1_Only_Severity_Probs (Kalibrasyon)", "only_sev_probs"),
        ("2_Deep + Plant_Disease_Context", "sev_plus_context"),
        ("3_Deep + GrabCut_HSV_Ratio", "sev_plus_phys"),
        ("4_Full_Hierarchical_Hybrid (exp7)", "full_hybrid"),
    ]

    ablation_rows = []
    hybrid_test_preds = None
    phys_test_preds = None

    for label, mode in modes:
        if mode is None:
            m_test = eval_predictions(y_test, pred_p_test, pred_d_test, pred_s_base_test)
            ablation_rows.append({"Varyant": label, **m_test})
            continue

        X_tr = build_features(val_d, mode)[hs_val]
        y_tr = y_val[hs_val, 2]
        X_te = build_features(test_d, mode)[hs_test]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_tr_s, y_tr)

        pred_s_te = pred_s_base_test.copy()
        pred_s_te[hs_test] = clf.predict(X_te_s)
        if mode == "full_hybrid":
            hybrid_test_preds = pred_s_te.copy()
        elif mode == "sev_plus_phys":
            phys_test_preds = pred_s_te.copy()

        m_test = eval_predictions(y_test, pred_p_test, pred_d_test, pred_s_te)
        ablation_rows.append({"Varyant": label, **m_test})

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(out_dir / "fusion_component_ablation.csv", index=False)

    seeds = [7, 13, 21, 42, 77, 99, 123, 256, 512, 2026]
    y_val_sev = y_val[hs_val, 2]
    multi_seed_all_variants = {}

    for label, mode in modes:
        if mode is None:
            continue
        X_v = build_features(val_d, mode)[hs_val]
        seed_f1s, seed_bals, seed_pdsas = [], [], []
        for sd in seeds:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd)
            oof = np.zeros_like(y_val_sev)
            for tr_i, va_i in skf.split(X_v, y_val_sev):
                sc = StandardScaler()
                clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=sd)
                clf.fit(sc.fit_transform(X_v[tr_i]), y_val_sev[tr_i])
                oof[va_i] = clf.predict(sc.transform(X_v[va_i]))
            full_oof = val_d["preds_s"].copy()
            full_oof[hs_val] = oof
            m = eval_predictions(y_val, val_d["probs_p"].argmax(1), val_d["probs_d"].argmax(1), full_oof)
            seed_f1s.append(m["macro_f1_severity"])
            seed_bals.append(m["balanced_acc_severity"])
            seed_pdsas.append(m["pdsa_strict"])

        multi_seed_all_variants[label] = dict(
            n_seeds=len(seeds),
            macro_f1_mean=round(float(np.mean(seed_f1s)) * 100, 3),
            macro_f1_std=round(float(np.std(seed_f1s)) * 100, 3),
            balanced_acc_mean=round(float(np.mean(seed_bals)) * 100, 3),
            balanced_acc_std=round(float(np.std(seed_bals)) * 100, 3),
            pdsa_strict_mean=round(float(np.mean(seed_pdsas)) * 100, 3),
            pdsa_strict_std=round(float(np.std(seed_pdsas)) * 100, 3),
        )

    mcnemar_full = mcnemar_test(y_test[hs_test, 2], pred_s_base_test[hs_test], hybrid_test_preds[hs_test])
    mcnemar_phys = mcnemar_test(y_test[hs_test, 2], pred_s_base_test[hs_test], phys_test_preds[hs_test])
    boot_full = bootstrap_ci(y_test[hs_test, 2], pred_s_base_test[hs_test], hybrid_test_preds[hs_test])
    boot_phys = bootstrap_ci(y_test[hs_test, 2], pred_s_base_test[hs_test], phys_test_preds[hs_test])

    m_single = MultiTaskNet("efficientnet_b0", pretrained=False)
    params_one = sum(p.numel() for p in m_single.parameters())
    cm_base = confusion_matrix(y_test[hs_test, 2], pred_s_base_test[hs_test], labels=[0, 1, 2])
    cm_hyb = confusion_matrix(y_test[hs_test, 2], hybrid_test_preds[hs_test], labels=[0, 1, 2])

    summary = dict(
        fusion_ablation=ablation_rows,
        multi_seed_10x5fold_val=multi_seed_all_variants,
        test_mcnemar_full_hybrid=mcnemar_full,
        test_mcnemar_phys_only=mcnemar_phys,
        test_bootstrap_95ci_full_hybrid=boot_full,
        test_bootstrap_95ci_phys_only=boot_phys,
        architecture_comparison=dict(
            single_task_3models_params=int(params_one * 3),
            hybrid_1backbone_params=int(params_one + (75 * 3 + 3)),
            param_reduction_pct=round((1 - (params_one + 228) / (params_one * 3)) * 100, 2),
            cm_severity_base_test=cm_base.tolist(),
            cm_severity_hybrid_test=cm_hyb.tolist(),
        )
    )

    (out_dir / "summary_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== 1. DÜZELTİLMİŞ FÜZYON BİLEŞENLERİ ABLASYONU (TEST KÜMESİ) ===")
    print(df_abl.to_string(index=False))
    print("\n=== 2 & 3. İSTATİSTİKSEL DOĞRULAMA & MİMARİ KARŞILAŞTIRMA ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()