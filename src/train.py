"""Reproducible training and evaluation pipeline for RetinaReach.

Trains:
1. Primary Model: EfficientNetB0 (transfer learning with ImageNet weights)
2. Comparison Model: Baseline 4-block CNN

Uses patient-level splitting (GroupShuffleSplit on patient_id) to prevent data leakage,
class-imbalance handling (patient-grouped balanced sampling + balanced class weights),
data augmentation, EarlyStopping, and ReduceLROnPlateau.
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    BASELINE_MODEL_PATH,
    COMPARISON_METRICS_PATH,
    DR_CLASSES,
    EFFICIENTNET_MODEL_PATH,
    EVALUATION_METRICS_PATH,
    IMAGE_SIZE,
    MODEL_CONFIG_PATH,
    MODEL_DIR,
    discover_dataset_paths,
)
from src.preprocessing import crop_black_borders, enhance_fundus_clahe

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_dataframe(csv_path: str, image_root: str, max_per_class: int | None = 700) -> pd.DataFrame:
    """Load CSV, resolve image paths, extract patient_id, and optionally cap per class."""
    df = pd.read_csv(csv_path)
    df["level"] = df["level"].astype(int)
    df["patient_id"] = df["image"].astype(str).apply(lambda x: x.split("_")[0])
    folder_map = {k: v["folder"] for k, v in DR_CLASSES.items()}
    df["filepath"] = df.apply(
        lambda r: os.path.join(image_root, folder_map[r["level"]], f"{r['image']}.png"),
        axis=1,
    )
    df = df[df["filepath"].apply(os.path.exists)].reset_index(drop=True)

    if max_per_class is not None:
        parts = []
        for cls_id in sorted(DR_CLASSES.keys()):
            sub = df[df["level"] == cls_id]
            if len(sub) > max_per_class:
                sub = sub.sample(n=max_per_class, random_state=SEED)
            parts.append(sub)
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    return df


def patient_level_split(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15):
    """Split dataframe into train, val, test with zero patient overlap."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    train_val_idx, test_idx = next(gss1.split(df, df["level"], groups=df["patient_id"]))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    relative_val = val_size / (1.0 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=SEED)
    train_idx, val_idx = next(gss2.split(train_val_df, train_val_df["level"], groups=train_val_df["patient_id"]))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
    return train_df, val_df, test_df


def load_preprocessed_array(filepath: str, mode: str = "efficientnet") -> np.ndarray:
    """Read, crop black borders, apply CLAHE, resize to IMAGE_SIZE."""
    bgr = cv2.imread(filepath)
    if bgr is None:
        return np.zeros((*IMAGE_SIZE, 3), dtype=np.float32)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = crop_black_borders(rgb)
    rgb = enhance_fundus_clahe(rgb)
    rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32)
    if mode == "baseline":
        arr = arr / 255.0
    return arr


def make_tf_dataset(
    df: pd.DataFrame,
    batch_size: int = 32,
    training: bool = False,
    mode: str = "efficientnet",
) -> tf.data.Dataset:
    """Create a tf.data.Dataset with on-the-fly OpenCV preprocessing and augmentation."""
    paths = df["filepath"].values
    labels = df["level"].values.astype(np.int32)

    def _py_load(path_bytes):
        p = path_bytes.numpy().decode("utf-8")
        return load_preprocessed_array(p, mode=mode)

    def _map_fn(path, label):
        img = tf.py_function(_py_load, [path], tf.float32)
        img.set_shape((*IMAGE_SIZE, 3))
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            if mode == "efficientnet":
                img = tf.image.random_brightness(img, max_delta=15.0)
                img = tf.clip_by_value(img, 0.0, 255.0)
            else:
                img = tf.image.random_brightness(img, max_delta=0.06)
                img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=min(len(df), 2048), seed=SEED)
    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_efficientnet_model(num_classes: int = 5) -> tf.keras.Model:
    """Build EfficientNetB0 transfer-learning classifier."""
    local_weights = MODEL_DIR / "efficientnetb0_notop.h5"
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=(*IMAGE_SIZE, 3),
    )
    if local_weights.exists():
        base.load_weights(str(local_weights))
        weights_source = "imagenet"
    else:
        try:
            base_inet = tf.keras.applications.EfficientNetB0(
                include_top=False,
                weights="imagenet",
                input_shape=(*IMAGE_SIZE, 3),
            )
            base.set_weights(base_inet.get_weights())
            weights_source = "imagenet"
        except Exception as exc:
            print(f"Warning: Could not load ImageNet weights ({exc}); initializing random weights.")
            weights_source = "random_init"

    # Freeze early layers and fine-tune top 20 layers (keeping BatchNorm frozen)
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False
    for layer in base.layers[-20:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="input_image")
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name=f"RetinaReach_EfficientNetB0_{weights_source}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_baseline_cnn(num_classes: int = 5) -> tf.keras.Model:
    """Build lightweight 4-block baseline CNN for comparison."""
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="input_image")
    x = inputs
    for filters in (32, 64, 128, 128):
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name="RetinaReach_Baseline_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset, y_true: np.ndarray, model_label: str) -> dict:
    """Run independent test evaluation and compute all required metrics."""
    t0 = time.perf_counter()
    y_prob = model.predict(test_ds, verbose=0)
    total_infer_s = time.perf_counter() - t0
    y_pred = np.argmax(y_prob, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5))).tolist()

    target_names = [DR_CLASSES[i]["name"] for i in range(5)]
    cls_report = classification_report(
        y_true, y_pred, labels=list(range(5)), target_names=target_names, output_dict=True, zero_division=0
    )

    y_bin = label_binarize(y_true, classes=list(range(5)))
    roc_auc_per_class = {}
    pr_auc_per_class = {}
    pr_curves = {}
    for i in range(5):
        if len(np.unique(y_bin[:, i])) > 1:
            roc_auc_per_class[DR_CLASSES[i]["short"]] = round(float(roc_auc_score(y_bin[:, i], y_prob[:, i])), 4)
            pr_auc_per_class[DR_CLASSES[i]["short"]] = round(float(average_precision_score(y_bin[:, i], y_prob[:, i])), 4)
            p, r, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
            step = max(1, len(p) // 40)
            pr_curves[DR_CLASSES[i]["short"]] = {
                "precision": [round(float(v), 4) for v in p[::step]],
                "recall": [round(float(v), 4) for v in r[::step]],
            }
        else:
            roc_auc_per_class[DR_CLASSES[i]["short"]] = None
            pr_auc_per_class[DR_CLASSES[i]["short"]] = None

    valid_aucs = [v for v in roc_auc_per_class.values() if v is not None]
    roc_auc_macro = round(float(np.mean(valid_aucs)), 4) if valid_aucs else None

    return {
        "model_name": model_label,
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc_macro_ovr": roc_auc_macro,
        "roc_auc_per_class": roc_auc_per_class,
        "pr_auc_per_class": pr_auc_per_class,
        "pr_curves": pr_curves,
        "confusion_matrix": cm,
        "per_class_report": cls_report,
        "avg_inference_ms_per_image": round((total_infer_s / max(1, len(y_true))) * 1000.0, 2),
    }


def save_evaluation_plots(eff_metrics: dict, base_metrics: dict):
    """Save confusion matrix and precision-recall comparison plots."""
    cm = np.array(eff_metrics["confusion_matrix"])
    labels = [DR_CLASSES[i]["short"] for i in range(5)]

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="EfficientNetB0 — Independent Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "confusion_matrix.png")
    plt.close(fig)

    # Precision-Recall Curve Plot
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    for cls_name, curve in eff_metrics.get("pr_curves", {}).items():
        ax.plot(curve["recall"], curve["precision"], label=f"{cls_name}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("EfficientNetB0 — Per-Class Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "pr_curves.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train RetinaReach DR classification models.")
    parser.add_argument("--epochs", type=int, default=6, help="Max training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--max-per-class", type=int, default=600, help="Max images per class (0 for full dataset).")
    args = parser.parse_args()

    ds_info = discover_dataset_paths()
    if not ds_info["found"]:
        raise FileNotFoundError("Dataset not found. Set RETINAREACH_DATASET_DIR or check archive (3).")

    max_pc = None if args.max_per_class <= 0 else args.max_per_class
    print(f"Discovering dataset at {ds_info['dataset_root']} (max_per_class={max_pc})...")
    df = build_dataframe(ds_info["csv_path"], ds_info["image_root"], max_per_class=max_pc)
    train_df, val_df, test_df = patient_level_split(df, test_size=0.15, val_size=0.15)

    print(
        f"Patient-level split -> Train: {len(train_df)} ({train_df['patient_id'].nunique()} patients), "
        f"Val: {len(val_df)} ({val_df['patient_id'].nunique()} patients), "
        f"Test: {len(test_df)} ({test_df['patient_id'].nunique()} patients)"
    )

    classes = np.array([0, 1, 2, 3, 4])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_df["level"].values)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    print("Balanced class weights:", class_weight_dict)

    callbacks_eff = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(str(EFFICIENTNET_MODEL_PATH), monitor="val_loss", save_best_only=True),
    ]

    print("\n--- Training Primary Model: EfficientNetB0 ---")
    train_ds_eff = make_tf_dataset(train_df, batch_size=args.batch_size, training=True, mode="efficientnet")
    val_ds_eff = make_tf_dataset(val_df, batch_size=args.batch_size, training=False, mode="efficientnet")
    test_ds_eff = make_tf_dataset(test_df, batch_size=args.batch_size, training=False, mode="efficientnet")

    eff_model = build_efficientnet_model()
    t_start = time.perf_counter()
    eff_hist = eff_model.fit(
        train_ds_eff,
        validation_data=val_ds_eff,
        epochs=args.epochs,
        class_weight=class_weight_dict,
        callbacks=callbacks_eff,
        verbose=1,
    )
    eff_train_sec = round(time.perf_counter() - t_start, 2)
    eff_model.save(str(EFFICIENTNET_MODEL_PATH))

    print("\n--- Training Comparison Model: Baseline CNN ---")
    train_ds_base = make_tf_dataset(train_df, batch_size=args.batch_size, training=True, mode="baseline")
    val_ds_base = make_tf_dataset(val_df, batch_size=args.batch_size, training=False, mode="baseline")
    test_ds_base = make_tf_dataset(test_df, batch_size=args.batch_size, training=False, mode="baseline")

    callbacks_base = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(str(BASELINE_MODEL_PATH), monitor="val_loss", save_best_only=True),
    ]
    base_model = build_baseline_cnn()
    t_start = time.perf_counter()
    base_hist = base_model.fit(
        train_ds_base,
        validation_data=val_ds_base,
        epochs=args.epochs,
        class_weight=class_weight_dict,
        callbacks=callbacks_base,
        verbose=1,
    )
    base_train_sec = round(time.perf_counter() - t_start, 2)
    base_model.save(str(BASELINE_MODEL_PATH))

    print("\n--- Independent Patient-Level Test Evaluation ---")
    y_test = test_df["level"].values
    eff_metrics = evaluate_model(eff_model, test_ds_eff, y_test, "EfficientNetB0 (Transfer Learning)")
    eff_metrics["training_time_sec"] = eff_train_sec
    eff_metrics["epochs_completed"] = len(eff_hist.history["loss"])
    eff_metrics["history"] = {k: [round(float(x), 4) for x in v] for k, v in eff_hist.history.items()}

    base_metrics = evaluate_model(base_model, test_ds_base, y_test, "Baseline 4-Block CNN")
    base_metrics["training_time_sec"] = base_train_sec
    base_metrics["epochs_completed"] = len(base_hist.history["loss"])
    base_metrics["history"] = {k: [round(float(x), 4) for x in v] for k, v in base_hist.history.items()}

    save_evaluation_plots(eff_metrics, base_metrics)

    model_config = {
        "model_version": "1.0.0",
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "image_size": list(IMAGE_SIZE),
        "num_classes": 5,
        "class_mapping": {str(k): v["name"] for k, v in DR_CLASSES.items()},
        "dataset_source": "APTOS / Diabetic Retinopathy Resized Dataset (trainLabels.csv)",
        "split_strategy": "Patient-level GroupShuffleSplit (70/15/15)",
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "primary_model_path": str(EFFICIENTNET_MODEL_PATH.name),
        "baseline_model_path": str(BASELINE_MODEL_PATH.name),
        "preprocessing": "Black-border crop + LAB CLAHE + 224x224 resize",
        "hardware": "CPU" if not tf.config.list_physical_devices("GPU") else "GPU",
    }

    MODEL_CONFIG_PATH.write_text(json.dumps(model_config, indent=2))
    EVALUATION_METRICS_PATH.write_text(json.dumps(eff_metrics, indent=2))
    COMPARISON_METRICS_PATH.write_text(
        json.dumps({"primary": eff_metrics, "baseline": base_metrics}, indent=2)
    )

    print("Saved model artifacts and real evaluation metrics to:", MODEL_DIR)
    print(f"EfficientNetB0 -> Acc: {eff_metrics['accuracy']}, F1-macro: {eff_metrics['f1_macro']}, ROC-AUC: {eff_metrics['roc_auc_macro_ovr']}")
    print(f"Baseline CNN   -> Acc: {base_metrics['accuracy']}, F1-macro: {base_metrics['f1_macro']}, ROC-AUC: {base_metrics['roc_auc_macro_ovr']}")


if __name__ == "__main__":
    main()
