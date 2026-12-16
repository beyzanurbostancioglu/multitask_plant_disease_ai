import os
import pandas as pd
import numpy as np
from PIL import Image
import imagehash
from tqdm import tqdm
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
OUT_DIR = "data_clean"
os.makedirs(OUT_DIR, exist_ok=True)

dfs = []
for split in ["train", "val", "test"]:
    csv_path = os.path.join(DATA_DIR, f"{split}.csv")
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            df_part = pd.read_csv(csv_path)
            if not df_part.empty:
                df_part["orig_split"] = split
                dfs.append(df_part)
                print(f"{split}.csv yüklendi: {len(df_part)} satır.")
        except pd.errors.EmptyDataError:
            print(f"{split}.csv boş olduğu için atlandı.")

full_df = pd.concat(dfs, ignore_index=True)
print(f"Toplam başlangıç görüntü sayısı: {len(full_df)}")

hashes = []
valid_indices = []

print("Perceptual Hash (pHash) değerleri hesaplanıyor...")
for idx, row in tqdm(full_df.iterrows(), total=len(full_df)):
    try:
        with Image.open(row["path"]) as img:
            h = imagehash.phash(img.convert("RGB"))
            hashes.append(h)
            valid_indices.append(idx)
    except Exception as e:
        print(f"Hatalı dosya atlandı: {row['path']} -> {e}")

full_df = full_df.loc[valid_indices].reset_index(drop=True)
full_df["phash_obj"] = hashes
full_df["phash_str"] = [str(h) for h in hashes]

label_conflicts = full_df.groupby("phash_str")["label_id"].nunique()
conflicting_hashes = set(label_conflicts[label_conflicts > 1].index)
if conflicting_hashes:
    before_conf = len(full_df)
    full_df = full_df[~full_df["phash_str"].isin(conflicting_hashes)].reset_index(drop=True)
    print(f"Farklı sınıfa etiketlenmiş çelişkili kopya (pHash=0) elenen: {before_conf - len(full_df)}")

before_exact = len(full_df)
full_df = full_df.drop_duplicates(subset=["phash_str"]).reset_index(drop=True)
print(f"Tam kopya (pHash=0) elenen görüntü sayısı: {before_exact - len(full_df)}")

print("Benzer görüntüler (Hamming distance <= 4) taranıyor...")
hash_arrays = np.array([h.hash.flatten() for h in full_df["phash_obj"]], dtype=np.uint8)
labels_arr = full_df["label_id"].to_numpy()
n = len(hash_arrays)
keep_mask = np.ones(n, dtype=bool)
THRESHOLD = 4

for i in tqdm(range(n)):
    if not keep_mask[i]:
        continue
    diffs = np.count_nonzero(hash_arrays[i + 1:] != hash_arrays[i], axis=1)
    similar_rel = np.where(diffs <= THRESHOLD)[0]
    for rel_idx in similar_rel:
        j = i + 1 + rel_idx
        if not keep_mask[j]:
            continue
        if labels_arr[j] != labels_arr[i]:
            keep_mask[i] = False
            keep_mask[j] = False
        else:
            keep_mask[j] = False

clean_df = full_df[keep_mask].drop(columns=["phash_obj"]).reset_index(drop=True)
print(f"Yakın benzerlik nedeniyle elenen görüntü sayısı: {n - len(clean_df)}")
print(f"Temizlenmiş nihai tekil görüntü sayısı: {len(clean_df)}")

MIN_SAMPLES_FOR_70_15_15 = 7
class_counts = clean_df["label_id"].value_counts()
rare_classes = class_counts[class_counts < MIN_SAMPLES_FOR_70_15_15].index.tolist()
if rare_classes:
    print(f"Uyarı: 70/15/15 tabakalı bölünme için yetersiz (<{MIN_SAMPLES_FOR_70_15_15}) örneğe sahip sınıflar çıkarılıyor: {rare_classes}")
    clean_df = clean_df[~clean_df["label_id"].isin(rare_classes)].reset_index(drop=True)

train_df, temp_df = train_test_split(
    clean_df,
    test_size=0.30,
    random_state=42,
    stratify=clean_df["label_id"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label_id"]
)

train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

if os.path.exists(os.path.join(DATA_DIR, "class_stats.csv")):
    pd.read_csv(os.path.join(DATA_DIR, "class_stats.csv")).to_csv(
        os.path.join(OUT_DIR, "class_stats.csv"), index=False
    )

print("\n--- YENİ TEMİZ VERİ BÖLÜNMESİ TAMAMLANDI ---")
print(f"Train         : {len(train_df)} örnek")
print(f"Validation    : {len(val_df)} örnek")
print(f"Test (Kilitli): {len(test_df)} örnek")