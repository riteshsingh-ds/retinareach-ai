"""Dataset inspection and integrity verification utility for RetinaReach."""
import os
import json
import cv2
import pandas as pd


def inspect_dataset(
    dataset_root: str = r"d:\Downloads\archive (3)",
    sample_check_count: int = 100,
) -> dict:
    csv_path = os.path.join(dataset_root, "trainLabels.csv")
    img_root = os.path.join(dataset_root, "colored_images", "colored_images")
    if not os.path.exists(img_root):
        img_root = os.path.join(dataset_root, "colored_images")

    folder_map = {
        0: "No_DR",
        1: "Mild",
        2: "Moderate",
        3: "Severe",
        4: "Proliferate_DR",
    }

    df = pd.read_csv(csv_path)
    df["patient_id"] = df["image"].astype(str).apply(lambda x: x.split("_")[0])

    # Verify all file paths exist
    missing_files = []
    for idx, row in df.iterrows():
        cls_folder = folder_map[int(row["level"])]
        p = os.path.join(img_root, cls_folder, f"{row['image']}.png")
        if not os.path.exists(p):
            missing_files.append(p)

    # Sample readability & shape check
    sample_df = df.sample(min(sample_check_count, len(df)), random_state=42)
    corrupt_files = []
    shapes = set()
    for _, row in sample_df.iterrows():
        cls_folder = folder_map[int(row["level"])]
        p = os.path.join(img_root, cls_folder, f"{row['image']}.png")
        if os.path.exists(p):
            img = cv2.imread(p)
            if img is None:
                corrupt_files.append(p)
            else:
                shapes.add(tuple(int(x) for x in img.shape))

    summary = {
        "dataset_root": dataset_root,
        "image_root": img_root,
        "csv_path": csv_path,
        "total_csv_rows": int(len(df)),
        "unique_patients": int(df["patient_id"].nunique()),
        "duplicate_image_ids": int(df["image"].duplicated().sum()),
        "null_values": {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
        "class_counts": {int(k): int(v) for k, v in df["level"].value_counts().sort_index().items()},
        "missing_files_count": len(missing_files),
        "sample_checked": int(len(sample_df)),
        "sample_corrupt_count": len(corrupt_files),
        "sample_shapes": [list(s) for s in sorted(shapes)],
        "cpu_count": os.cpu_count(),
    }
    return summary


if __name__ == "__main__":
    info = inspect_dataset()
    print(json.dumps(info, indent=2))
