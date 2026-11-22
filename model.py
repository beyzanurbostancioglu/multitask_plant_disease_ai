import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from class_map import PLANTS, DISEASE_KEYS


class CoralHead(nn.Module):
    """CORAL Ordinal Regression katmanı (ortak ağırlık + K-1 eşik bias'ı)."""
    def __init__(self, in_features, num_classes=3, drop=0.3):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, x):
        z = self.fc(self.drop(x))
        return z + self.biases


def decode_severity(logits, ordinal=False):
    """Logitlerden sınıf indeksini (0, 1, 2) üretir."""
    if not ordinal:
        return logits.argmax(dim=1)
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1)


class MultiTaskNet(nn.Module):
    """Standart paralel çok görevli model (Baseline & Ablasyonlar)."""
    def __init__(self, backbone="efficientnet_b0", pretrained=True, drop=0.3, ordinal=False):
        super().__init__()
        self.ordinal = ordinal
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        f = self.backbone.num_features
        mk = lambda n: nn.Sequential(nn.Dropout(drop), nn.Linear(f, n))
        self.head_plant = mk(len(PLANTS))
        self.head_disease = mk(len(DISEASE_KEYS))
        self.head_sev = CoralHead(f, 3, drop) if ordinal else mk(3)

    def forward(self, x):
        f = self.backbone(x)
        return self.head_plant(f), self.head_disease(f), self.head_sev(f)


class LesionColorExtractor(nn.Module):
    """GPU üzerinde ImageNet-normalize tensörden HSV tabanlı 6 fiziksel lezyon/renk özniteliği çıkarır."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x):
        # ImageNet normalizasyonunu geri al -> [0, 1] RGB
        rgb = (x.float() * self.std + self.mean).clamp(0.0, 1.0)
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]

        maxc, _ = rgb.max(dim=1)
        minc, _ = rgb.min(dim=1)
        diff = maxc - minc

        # Hue [0, 180] (OpenCV ölçeği), Saturation [0, 255], Value [0, 255]
        h = torch.zeros_like(maxc)
        mask_r = (maxc == r) & (diff > 1e-6)
        mask_g = (maxc == g) & (diff > 1e-6)
        mask_b = (maxc == b) & (diff > 1e-6)

        h[mask_r] = (30.0 * ((g[mask_r] - b[mask_r]) / diff[mask_r])) % 180.0
        h[mask_g] = 30.0 * ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 60.0
        h[mask_b] = 30.0 * ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 120.0

        s = torch.where(maxc > 1e-6, (diff / (maxc + 1e-6)) * 255.0, torch.zeros_like(maxc))
        v = maxc * 255.0

        # Yaprak, parlama, sağlıklı yeşil, klorotik sarı ve nekrotik kahverengi maskeleri
        glare = (s < 30.0) & (v > 210.0)
        leaf = (s > 35.0) & (v > 30.0) & (~glare)
        leaf_area = leaf.flatten(1).sum(dim=1).clamp(min=1.0)

        green = leaf & (h >= 33.0) & (h <= 90.0) & (s >= 35.0) & (v >= 35.0)
        chlorotic = leaf & (h >= 18.0) & (h < 33.0) & (s >= 40.0)   # Sararma
        necrotic = leaf & ((h < 18.0) | (v < 95.0)) & (~green)       # Kahverengi/Koyu lezyon
        lesion = leaf & (~green)

        r_green = green.flatten(1).sum(dim=1) / leaf_area
        r_chlor = chlorotic.flatten(1).sum(dim=1) / leaf_area
        r_necro = necrotic.flatten(1).sum(dim=1) / leaf_area
        r_lesion = lesion.flatten(1).sum(dim=1) / leaf_area
        s_std = s.flatten(1).std(dim=1) / 255.0
        v_std = v.flatten(1).std(dim=1) / 255.0

        return torch.stack([r_green, r_chlor, r_necro, r_lesion, s_std, v_std], dim=1)


class HLA_MultiTaskNet(nn.Module):
    """
    Özgün Mimari (Faz 4): Hierarchical Lesion-Aware Multi-Task Network
    1) Uzamsal Dikkat (Spatial Attention) ile lezyon bölgelerine odaklanır.
    2) Bitki ve Hastalık olasılıklarıyla Şiddet özniteliklerini FiLM ile koşullandırır.
    3) HSV tabanlı fiziksel lezyon/renk vektörünü derin özniteliklerle birleştirir.
    """
    def __init__(self, backbone="efficientnet_b0", pretrained=True, drop=0.3, ordinal=False):
        super().__init__()
        self.ordinal = ordinal
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="")
        f = self.backbone.num_features

        # Uzamsal Dikkat (Spatial Attention) Modülü
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(f, f // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(f // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(f // 4, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        # Birincil Görev Başlıkları (Bitki ve Hastalık)
        self.head_plant = nn.Sequential(nn.Dropout(drop), nn.Linear(f, len(PLANTS)))
        self.head_disease = nn.Sequential(nn.Dropout(drop), nn.Linear(f, len(DISEASE_KEYS)))

        # Hiyerarşik FiLM Koşullandırma (Bitki + Hastalık olasılıkları -> Şiddet ölçek/kaydırma)
        cond_dim = len(PLANTS) + len(DISEASE_KEYS)
        self.film_net = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, f * 2)  # gamma ve beta
        )

        # Fiziksel Lezyon/Renk Çıkarıcı & Kodlayıcı
        self.lesion_extractor = LesionColorExtractor()
        self.phys_mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 64),
            nn.SiLU(inplace=True)
        )

        # Füzyon Sonrası Şiddet Başlığı (f + 64 boyut)
        fused_dim = f + 64
        self.head_sev = CoralHead(fused_dim, 3, drop) if ordinal else nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(fused_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(drop * 0.5),
            nn.Linear(256, 3)
        )

    def forward(self, x):
        # 1. Uzamsal Öznitelik Haritası + Dikkat Ağırlıklandırma
        feat_map = self.backbone(x)                         # (B, C, H, W)
        attn = self.spatial_attn(feat_map)                  # (B, 1, H, W)
        f_global = (feat_map * (1.0 + attn)).mean(dim=(2, 3))  # Residual Spatial Attention + GAP

        # 2. Bitki ve Hastalık Tahminleri
        out_plant = self.head_plant(f_global)
        out_disease = self.head_disease(f_global)

        # 3. Hiyerarşik FiLM Koşullandırma (Bitki ve Hastalık bilgisi Şiddet uzayını modüle eder)
        cond_probs = torch.cat([F.softmax(out_plant.detach(), dim=1),
                                F.softmax(out_disease.detach(), dim=1)], dim=1)
        gamma_beta = self.film_net(cond_probs)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        f_sev_cond = f_global * (1.0 + torch.tanh(gamma)) + beta

        # 4. Fiziksel Lezyon/Renk Vektörü ile Çok Modlu Füzyon
        phys_feats = self.lesion_extractor(x)
        phys_emb = self.phys_mlp(phys_feats)
        f_fused = torch.cat([f_sev_cond, phys_emb], dim=1)

        out_sev = self.head_sev(f_fused)
        return out_plant, out_disease, out_sev