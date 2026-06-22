# ============================================================================
# STAGE 1: COMPLETE BASELINE MODEL RECREATION
# Ahammed et al. (CVPRW 2025) - ISIC-DICM-17K Dataset
# 
# This code recreates the baseline model from the published paper.
# Ready to run end-to-end in Google Colab.
# ============================================================================

from google.colab import drive
drive.mount('/content/drive')

import os
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import json
import warnings
warnings.filterwarnings('ignore')

import random
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.optimizers import Adam

print("="*80)
print("STAGE 1: BASELINE MODEL RECREATION")
print("="*80)

# ============================================================================
# STEP 1: CHECK GPU
# ============================================================================
print("\n" + "="*80)
print("STEP 1: GPU VERIFICATION")
print("="*80)

gpus = tf.config.list_physical_devices('GPU')
print("GPUs available: " + str(len(gpus)))
if not gpus:
    print("WARNING: No GPU detected. Training will be VERY slow on CPU.")
else:
    print("GPU available: " + str(gpus))

# ============================================================================
# STEP 2: LOAD CSV
# ============================================================================
print("\n" + "="*80)
print("STEP 2: LOAD DATASET")
print("="*80)

DATA_PATH = "/content/drive/MyDrive/Dissertation/isic-dicm-17k"
IMAGE_PATH = os.path.join(DATA_PATH, "images")

csv_options = [
    os.path.join(DATA_PATH, "isic-dicm-17k.csv"),
    os.path.join(DATA_PATH, "isic-dicm-17k__1_.csv"),
    os.path.join(DATA_PATH, "metadata.csv"),
]

csv_path = None
for path in csv_options:
    if os.path.exists(path):
        csv_path = path
        print("Found CSV: " + os.path.basename(path))
        break

if csv_path is None:
    raise FileNotFoundError("No CSV found in " + DATA_PATH)

df = pd.read_csv(csv_path)
print("Loaded: " + str(len(df)) + " rows, " + str(len(df.columns)) + " columns")

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError("Image folder not found: " + IMAGE_PATH)
print("Image folder confirmed: " + IMAGE_PATH)

# ============================================================================
# STEP 3: CREATE BINARY LABELS
# ============================================================================
print("\n" + "="*80)
print("STEP 3: CREATE BINARY LABELS")
print("="*80)

def map_label(val):
    val = str(val).lower().strip()
    if val in ['malignant', 'indeterminate/malignant']:
        return 1
    return 0

df["label"] = df["diagnosis_1"].fillna("unknown").apply(map_label)

print("Label distribution:")
print("  Benign (0): " + str((df['label']==0).sum()))
print("  Malignant (1): " + str((df['label']==1).sum()))
print("  Malignant percentage: " + str(round(df['label'].mean()*100, 1)) + "%")

# ============================================================================
# STEP 4: CLEAN AND ENCODE METADATA
# ============================================================================
print("\n" + "="*80)
print("STEP 4: CLEAN AND ENCODE METADATA")
print("="*80)

df = df.rename(columns={"isic_id": "image_id", "age_approx": "age"})
df = df[["image_id", "age", "sex", "anatom_site_general", "label"]].copy()

# Impute missing values
df["age"] = pd.to_numeric(df["age"], errors='coerce')
df["age"] = df["age"].fillna(df["age"].median()).astype(float)
df["sex"] = df["sex"].fillna(df["sex"].mode()[0]).astype(str).str.lower().str.strip()
df["anatom_site_general"] = (df["anatom_site_general"]
                              .fillna("unknown")
                              .astype(str).str.lower().str.strip())

# Normalize age to [0, 1]
age_min, age_max = df["age"].min(), df["age"].max()
df["age_norm"] = (df["age"] - age_min) / (age_max - age_min)

# Binary encode sex (female=1, male=0)
df["sex_enc"] = (df["sex"] == "female").astype(int)

# Consolidate torso sites
def normalise_site(s):
    if s in ['anterior torso', 'posterior torso', 'lateral torso']:
        return 'torso'
    return s

df["site_norm"] = df["anatom_site_general"].apply(normalise_site)

# 7 site categories
site_mapping = {
    'head/neck': 0,
    'torso': 1,
    'upper extremity': 2,
    'lower extremity': 3,
    'palms/soles': 4,
    'oral/genital': 5,
    'unknown': 6,
}

NUM_SITES = 7
df["site_idx"] = df["site_norm"].map(site_mapping).fillna(6).astype(int)

# Build one-hot encoding for sites
site_onehot = np.zeros((len(df), NUM_SITES), dtype=np.float32)
for i, idx in enumerate(df["site_idx"]):
    site_onehot[i, int(idx)] = 1.0

# Final metadata vector: [age_norm, sex_enc, site_0..site_6] = 9-dim
META_DIM = 2 + NUM_SITES
df["metadata_vector"] = [
    np.concatenate([[a], [s], oh])
    for a, s, oh in zip(df["age_norm"], df["sex_enc"], site_onehot)
]

print("Metadata vector dimension: " + str(META_DIM))
print("Missing values check:")
print(df[['age','sex','anatom_site_general']].isnull().sum())

# ============================================================================
# STEP 5: TRAIN/VAL/TEST SPLIT
# ============================================================================
print("\n" + "="*80)
print("STEP 5: DATA SPLIT")
print("="*80)

train_df, temp_df = train_test_split(
    df, test_size=0.4, random_state=SEED, stratify=df["label"])
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=SEED, stratify=temp_df["label"])

print("Train: " + str(len(train_df)) + " (" + str(round(train_df['label'].mean()*100, 1)) + "% malignant)")
print("Val: " + str(len(val_df)) + " (" + str(round(val_df['label'].mean()*100, 1)) + "% malignant)")
print("Test: " + str(len(test_df)) + " (" + str(round(test_df['label'].mean()*100, 1)) + "% malignant)")

# Save test set
test_df.to_csv(os.path.join(DATA_PATH, "test_set.csv"), index=False)
print("Test set saved")

# ============================================================================
# STEP 6: TF.DATA PIPELINE
# ============================================================================
print("\n" + "="*80)
print("STEP 6: BUILD DATA PIPELINE")
print("="*80)

IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def load_and_preprocess(image_id, meta, label):
    """Load and preprocess image"""
    image_id = image_id.numpy().decode("utf-8").replace(".jpg", "")
    path = os.path.join(IMAGE_PATH, image_id + ".jpg")

    img = cv2.imread(path)
    if img is None:
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        scale = max(IMG_SIZE / h, IMG_SIZE / w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        h2, w2 = img.shape[:2]
        top = (h2 - IMG_SIZE) // 2
        left = (w2 - IMG_SIZE) // 2
        img = img[top:top+IMG_SIZE, left:left+IMG_SIZE]

    if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = preprocess_input(img.astype(np.float32))
    return img, meta, label

def train_map(image_id, meta, label):
    img, meta, label = tf.py_function(
        load_and_preprocess,
        [image_id, meta, label],
        [tf.float32, tf.float32, tf.float32])
    img.set_shape([IMG_SIZE, IMG_SIZE, 3])
    meta.set_shape([META_DIM])
    label.set_shape([])
    
    # Data augmentation
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.9, 1.1)
    return {"image_input": img, "meta_input": meta}, label

def val_map(image_id, meta, label):
    img, meta, label = tf.py_function(
        load_and_preprocess,
        [image_id, meta, label],
        [tf.float32, tf.float32, tf.float32])
    img.set_shape([IMG_SIZE, IMG_SIZE, 3])
    meta.set_shape([META_DIM])
    label.set_shape([])
    return {"image_input": img, "meta_input": meta}, label

def make_dataset(dataframe, is_train=True):
    ids = dataframe["image_id"].values
    metas = np.stack(dataframe["metadata_vector"].values).astype(np.float32)
    labels = dataframe["label"].values.astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((ids, metas, labels))
    if is_train:
        ds = ds.shuffle(buffer_size=len(dataframe), seed=SEED)
    ds = ds.map(train_map if is_train else val_map, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

train_ds = make_dataset(train_df, is_train=True)
val_ds = make_dataset(val_df, is_train=False)
test_ds = make_dataset(test_df, is_train=False)

# Verify shapes
for batch_x, batch_y in train_ds.take(1):
    print("Image batch shape: " + str(batch_x['image_input'].shape))
    print("Meta batch shape: " + str(batch_x['meta_input'].shape))
    print("Label batch shape: " + str(batch_y.shape))

# ============================================================================
# STEP 7: BUILD MODEL
# ============================================================================
print("\n" + "="*80)
print("STEP 7: BUILD MODEL")
print("="*80)

image_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
meta_input = Input(shape=(META_DIM,), name="meta_input")

# Image branch - EfficientNetB3
base = EfficientNetB3(
    include_top=False,
    weights="imagenet",
    input_tensor=image_input)
base.trainable = False  # Frozen for warm-up

x = GlobalAveragePooling2D()(base.output)
x = Dense(256, activation="relu")(x)
x = BatchNormalization()(x)
image_feat = Dropout(0.3)(x)

# Metadata branch
m = Dense(64, activation="relu")(meta_input)
m = BatchNormalization()(m)
meta_feat = Dropout(0.3)(m)

# Fusion
combined = Concatenate()([image_feat, meta_feat])
z = Dense(128, activation="relu")(combined)
z = BatchNormalization()(z)
z = Dropout(0.3)(z)
z = Dense(64, activation="relu")(z)
z = BatchNormalization()(z)
z = Dropout(0.3)(z)
output = Dense(1, activation="sigmoid")(z)

model = Model([image_input, meta_input], output)
print("Model built: " + str(model.count_params()) + " parameters")

# ============================================================================
# STEP 8: PHASE 1 - WARM-UP
# ============================================================================
print("\n" + "="*80)
print("STEP 8: PHASE 1 - WARM-UP (FROZEN BACKBONE)")
print("="*80)

WARMUP_EPOCHS = 5
TOTAL_EPOCHS = 100
initial_lr = 1e-4

model.compile(
    optimizer=Adam(learning_rate=initial_lr * 0.1),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

print("Training Phase 1 (5 epochs with frozen backbone)...")
warmup_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=WARMUP_EPOCHS,
    verbose=1)

print("Warm-up complete. Best val AUC: " + str(round(max(warmup_history.history['val_auc']), 4)))

# ============================================================================
# STEP 9: PHASE 2 - FINE-TUNING
# ============================================================================
print("\n" + "="*80)
print("STEP 9: PHASE 2 - FINE-TUNING (UNFROZEN BACKBONE)")
print("="*80)

base.trainable = True  # Unfreeze

def cosine_lr(epoch, lr):
    phase2_epoch = epoch - WARMUP_EPOCHS
    if phase2_epoch < 0:
        return initial_lr * 0.1
    progress = phase2_epoch / (TOTAL_EPOCHS - WARMUP_EPOCHS)
    return float(initial_lr * 0.5 * (1 + np.cos(np.pi * progress)))

model.compile(
    optimizer=Adam(learning_rate=initial_lr),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

callbacks = [
    EarlyStopping(
        monitor='val_auc', mode='max',
        patience=10, restore_best_weights=True, verbose=1),
    ModelCheckpoint(
        os.path.join(DATA_PATH, 'best_model_stage1.keras'),
        monitor='val_auc', save_best_only=True, mode='max', verbose=1),
    LearningRateScheduler(cosine_lr, verbose=0),
]

print("Training Phase 2 (95 epochs with unfrozen backbone)...")
finetune_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=TOTAL_EPOCHS,
    initial_epoch=WARMUP_EPOCHS,
    callbacks=callbacks,
    verbose=1)

# ============================================================================
# STEP 10: EVALUATION
# ============================================================================
print("\n" + "="*80)
print("STEP 10: EVALUATION")
print("="*80)

# Get best AUC
all_val_auc = warmup_history.history['val_auc'] + finetune_history.history['val_auc']
best_auc = max(all_val_auc)
best_epoch = np.argmax(all_val_auc) + 1

print("\nTRAINING COMPLETE!")
print("Best Validation AUC: " + str(round(best_auc, 4)))
print("Best Epoch: " + str(best_epoch))
print("Target AUC: 0.8851")
print("Achievement: " + str(round(best_auc/0.8851*100, 1)) + "%")

# ============================================================================
# STEP 11: TEST EVALUATION
# ============================================================================
print("\n" + "="*80)
print("STEP 11: TEST SET EVALUATION")
print("="*80)

# Load best model
best_model = tf.keras.models.load_model(os.path.join(DATA_PATH, 'best_model_stage1.keras'))

# Evaluate on test set
test_loss, test_acc, test_auc = best_model.evaluate(test_ds, verbose=0)
print("\nTest Set Results:")
print("Loss: " + str(round(test_loss, 4)))
print("Accuracy: " + str(round(test_acc, 4)))
print("AUC: " + str(round(test_auc, 4)))

print("\n" + "="*80)
print("STAGE 1 COMPLETE!")
print("="*80)
print("\nModel saved: " + os.path.join(DATA_PATH, 'best_model_stage1.keras'))
print("Ready for Stage 2: Synthetic Clinical Notes Generation")

