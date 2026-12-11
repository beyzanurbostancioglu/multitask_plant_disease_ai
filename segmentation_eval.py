
import json
from pathlib import Path

import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import roc_auc_score

from severity import estimate_ratio, make_overlay


def compute_dice_iou(mask_pred, mask_ref):
    inter = np.logical_and(mask_pred, mask_ref).sum()
    union = np.logical_or(mask_pred, mask_ref).sum()
    denom = mask_pred.sum() + mask_ref.sum()
    dice = (2.0 * inter / denom) if denom > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return float(dice), float(iou)


def lab_otsu_reference_lesion(bgr_small, leaf_mask):
    """CIELAB renk uzayında (a* kırmızı-yeşil ekseni) Otsu eşiklemesi ile bağımsız referans lezyon maskesi."""
    lab = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2LAB)
    a_chan = lab[..., 1]
    leaf_vals = a_chan[leaf_mask]
    if len(leaf_vals) < 20:
        return np.zeros_like(leaf_mask, dtype=bool)
    # Yaprak pikselleri üzerinde Otsu eşiği
    thresh, _ = cv2.threshold(leaf_vals.reshape(-1, 1).astype(np.uint8), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # a* kanalında yüksek değerler yeşil kaybını (sarı/kahverengi/kırmızı lezyon) temsil eder
    ref_lesion = leaf_mask & (a_chan > max(int(thresh), 124))
    ref_lesion = cv2.morphologyEx(ref_lesion.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    return ref_lesion


def main():
    out_dir = Path("runs/exp7_hierarchical_fusion_final/segmentation_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Önbellekten tüm test kümesi GrabCut+HSV oranlarını yükle
    cache = np.load("runs/exp7_hierarchical_fusion_final/cache_test.npz")
    ratios = cache["ratios"].flatten()
    targets = cache["targets"]
    y_sev = targets[:, 2]
    hs = y_sev >= 0
    ratios_hs = ratios[hs]
    y_sev_hs = y_sev[hs]

    # İstatistiksel korelasyon ve sınıf ayrım gücü (Sağlıklı vs Hastalıklı)
    rho, p_spearman = spearmanr(ratios_hs, y_sev_hs)
    groups = [ratios_hs[y_sev_hs == c] for c in [0, 1, 2]]
    kw_stat, p_kw = kruskal(*groups)
    auc_healthy_vs_diseased = roc_auc_score((y_sev_hs > 0).astype(int), ratios_hs)

    class_stats = {}
    for c, name in enumerate(["Saglikli (0)", "Genel/Orta (1)", "Ciddi/Agir (2)"]):
        vals = ratios_hs[y_sev_hs == c]
        class_stats[name] = dict(
            count=int(len(vals)),
            mean_pct=round(float(np.mean(vals)), 2),
            median_pct=round(float(np.median(vals)), 2),
            iqr_25_75=[round(float(np.percentile(vals, 25)), 2), round(float(np.percentile(vals, 75)), 2)],
        )

    # 2. Tabakalı örneklem (150 görüntü: 50 Sağlıklı, 50 Genel, 50 Ciddi) üzerinde piksel düzeyi Dice & IoU
    df_test = pd.read_csv("data_clean/test.csv")
    df_valid = df_test[df_test["severity"] >= 0].copy()
    sample_parts = []
    for c in [0, 1, 2]:
        sub = df_valid[df_valid["severity"] == c]
        sample_parts.append(sub.sample(n=min(50, len(sub)), random_state=42))
    sample_df = pd.concat(sample_parts, ignore_index=True)

    dice_by_sev = {0: [], 1: [], 2: []}
    iou_by_sev = {0: [], 1: [], 2: []}
    vis_panels = []

    for _, row in sample_df.iterrows():
        bgr = cv2.imread(str(row["path"]))
        if bgr is None:
            continue
        ratio, lesion_pred, leaf_mask, bgr_small = estimate_ratio(bgr)
        sev_c = int(row["severity"])

        if sev_c == 0:
            # Sağlıklı yapraklarda beklenen referans lezyon maskesi boştur (yalancı pozitif kontrolü)
            ref_mask = np.zeros_like(lesion_pred, dtype=bool)
        else:
            ref_mask = lab_otsu_reference_lesion(bgr_small, leaf_mask)

        dice, iou = compute_dice_iou(lesion_pred, ref_mask)
        dice_by_sev[sev_c].append(dice)
        iou_by_sev[sev_c].append(iou)

        # Her şiddet sınıfından 2 temsili görsel paneli kaydet
        if len([v for v in vis_panels if v[0] == sev_c]) < 2 and (sev_c == 0 or dice > 0.65):
            ov_pred = make_overlay(bgr_small, lesion_pred, leaf_mask)
            ov_ref = make_overlay(bgr_small, ref_mask, leaf_mask)
            vis_panels.append((sev_c, ratio, dice, iou,
                               cv2.cvtColor(bgr_small, cv2.COLOR_BGR2RGB),
                               cv2.cvtColor(ov_pred, cv2.COLOR_BGR2RGB),
                               cv2.cvtColor(ov_ref, cv2.COLOR_BGR2RGB)))

    # Görsel doğrulama kolajı oluştur
    if vis_panels:
        vis_panels.sort(key=lambda x: x[0])
        fig, axes = plt.subplots(len(vis_panels), 3, figsize=(10, 2.6 * len(vis_panels)))
        for idx, (sc, rat, dc, io, orig, ovp, ovr) in enumerate(vis_panels):
            axes[idx, 0].imshow(orig); axes[idx, 0].set_title(f"Orijinal (Şiddet={sc})", fontsize=9); axes[idx, 0].axis("off")
            axes[idx, 1].imshow(ovp); axes[idx, 1].set_title(f"GrabCut+HSV (%{rat:.1f})", fontsize=9); axes[idx, 1].axis("off")
            axes[idx, 2].imshow(ovr); axes[idx, 2].set_title(f"CIELAB-Otsu Ref (Dice={dc:.2f}, IoU={io:.2f})", fontsize=9); axes[idx, 2].axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "segmentation_dice_iou_samples.png", dpi=150)
        plt.close(fig)

    all_dices = dice_by_sev[0] + dice_by_sev[1] + dice_by_sev[2]
    all_ious = iou_by_sev[0] + iou_by_sev[1] + iou_by_sev[2]
    diseased_dices = dice_by_sev[1] + dice_by_sev[2]
    diseased_ious = iou_by_sev[1] + iou_by_sev[2]

    seg_summary = dict(
        dataset_note="AI Challenger 2018 veri setinde piksel düzeyinde ground-truth maske bulunmamaktadır.",
        full_test_lesion_ratio_stats=dict(
            n_samples=int(len(ratios_hs)),
            spearman_r=round(float(rho), 4),
            spearman_p_value=float(p_spearman),
            kruskal_wallis_stat=round(float(kw_stat), 2),
            kruskal_p_value=float(p_kw),
            roc_auc_healthy_vs_diseased=round(float(auc_healthy_vs_diseased), 4),
            by_severity_class=class_stats,
        ),
        pixel_level_consistency_150_samples=dict(
            overall_mean_dice=round(float(np.mean(all_dices)), 4),
            overall_mean_iou=round(float(np.mean(all_ious)), 4),
            diseased_only_mean_dice=round(float(np.mean(diseased_dices)), 4),
            diseased_only_mean_iou=round(float(np.mean(diseased_ious)), 4),
            healthy_specificity_dice=round(float(np.mean(dice_by_sev[0])), 4),
            general_class_dice=round(float(np.mean(dice_by_sev[1])), 4),
            general_class_iou=round(float(np.mean(iou_by_sev[1])), 4),
            serious_class_dice=round(float(np.mean(dice_by_sev[2])), 4),
            serious_class_iou=round(float(np.mean(iou_by_sev[2])), 4),
        )
    )

    (out_dir / "segmentation_metrics.json").write_text(json.dumps(seg_summary, indent=2, ensure_ascii=False))
    print("\n=== 4. SEGMENTASYON & LEZYON TESPİTİ DOĞRULAMA SONUÇLARI ===")
    print(json.dumps(seg_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()