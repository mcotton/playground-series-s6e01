#!/usr/bin/env python3
"""
TabM Training Script for Student Test Score Prediction
Generates OOF predictions and test predictions with real-time training feedback.
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from tabm import TabM

from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.compose import ColumnTransformer

from tqdm import tqdm
import sys
import time

from common import (
    copy_data, clean_data, make_new_features,
    get_target, get_features
)


# =============================================================================
# Configuration
# =============================================================================
CONFIG = {
    'n_epochs': 125,
    'batch_size': 8192,
    'n_splits': 5,
    'learning_rate': 1e-3,  # Reduced from 5e-3
    'min_lr': 1e-5,
    'weight_decay': 1e-2,  # Regularization
    'random_state': 123,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'print_every': 5,
    'patience': 15,  # Early stopping patience
}

# Columns to target encode
TARGET_ENCODE_COLS = [
    'oridinals__sleep_quality', 'oridinals__facility_rating', 'remainder__age',
    'remainder__study_hours', 'remainder__class_attendance',
    'remainder__sleep_hours', 'sleep_quality_interaction', 'study_sleep_ratio'
]


def print_config():
    """Print training configuration."""
    print("\n" + "=" * 60)
    print("TabM Training Configuration")
    print("=" * 60)
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print("=" * 60 + "\n")


def load_and_preprocess_data():
    """Load data and apply preprocessing pipeline."""
    print("Loading data...")
    orig_train_df = pd.read_csv('archive/train.csv')
    orig_test_df = pd.read_csv('archive/test.csv')

    print("Applying preprocessing pipeline...")
    train_df = (orig_train_df
        .pipe(copy_data)
        .pipe(clean_data)
        .pipe(make_new_features)
    )

    test_df = (orig_test_df
        .pipe(copy_data)
        .pipe(clean_data)
        .pipe(make_new_features)
    )

    print(f"  Train shape: {train_df.shape}")
    print(f"  Test shape: {test_df.shape}")

    return train_df, test_df


def encode_features(train_df, test_df):
    """Apply feature encoding."""
    print("Encoding features...")

    target = get_target()
    features = get_features(train_df)

    X_train = train_df[features].copy()
    y_train = train_df[target]
    X_test = test_df[features].copy()

    # Column transformer for encoding
    ct = ColumnTransformer([
        ('oridinals',
         OrdinalEncoder(categories=[
            ['poor', 'average', 'good'],      # for sleep_quality
            ['low', 'medium', 'high']         # for facility_rating
         ]),
         ['sleep_quality', 'facility_rating']),
        ('one-hots',
         OneHotEncoder(drop='first', sparse_output=False),
         ['gender', 'course', 'internet_access', 'study_method', 'exam_difficulty']
        ),
    ], remainder='passthrough')

    ct.set_output(transform='pandas')
    X_train_encoded = ct.fit_transform(X_train)
    X_test_encoded = ct.transform(X_test)

    # Add interaction features
    X_train_encoded['sleep_quality_interaction'] = (
        X_train_encoded['remainder__sleep_hours'] * X_train_encoded['oridinals__sleep_quality']
    )
    X_train_encoded['study_sleep_ratio'] = (
        X_train_encoded['remainder__study_hours'] / X_train_encoded['remainder__sleep_hours']
    )

    X_test_encoded['sleep_quality_interaction'] = (
        X_test_encoded['remainder__sleep_hours'] * X_test_encoded['oridinals__sleep_quality']
    )
    X_test_encoded['study_sleep_ratio'] = (
        X_test_encoded['remainder__study_hours'] / X_test_encoded['remainder__sleep_hours']
    )

    print(f"  Encoded train shape: {X_train_encoded.shape}")
    print(f"  Features: {list(X_train_encoded.columns)}")

    return X_train_encoded, X_test_encoded, y_train


def apply_target_encoding(X_tr, X_val, y_tr, cols):
    """Apply target encoding from training fold to both train and validation."""
    X_tr = X_tr.copy()
    X_val = X_val.copy()

    for col in cols:
        means = y_tr.groupby(X_tr[col]).mean()
        X_tr[f"{col}_target_enc"] = X_tr[col].map(means).astype('float64')
        X_val[f"{col}_target_enc"] = X_val[col].map(means).astype('float64')

    # Fill NaN from unseen values
    X_val = X_val.fillna(y_tr.mean())

    return X_tr, X_val


def train_epoch(model, train_loader, optimizer, loss_fn, device):
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0
    n_batches = 0

    for X_batch, y_batch in train_loader:
        output = model(X_batch)
        pred = output.mean(dim=1).squeeze()
        loss = loss_fn(pred, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def validate(model, X_val_tensor, y_val, batch_size, device):
    """Run validation and return predictions and RMSE."""
    model.eval()
    preds = []

    with torch.no_grad():
        for i in range(0, len(X_val_tensor), batch_size):
            X_batch = X_val_tensor[i:i+batch_size]
            output = model(X_batch)
            batch_preds = output.mean(dim=1).squeeze().cpu().numpy()
            preds.append(batch_preds)

    preds = np.concatenate(preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return preds, rmse


def train_fold(fold, train_idx, val_idx, X_train_encoded, y_train, device, config):
    """Train a single fold with real-time progress."""
    print(f"\n{'=' * 60}")
    print(f"FOLD {fold + 1}/{config['n_splits']}")
    print(f"{'=' * 60}")

    # Split data
    X_tr = X_train_encoded.iloc[train_idx].copy()
    X_val = X_train_encoded.iloc[val_idx].copy()
    y_tr = y_train.iloc[train_idx]
    y_val = y_train.values[val_idx]

    print(f"  Train size: {len(X_tr)}, Val size: {len(X_val)}")

    # Target encoding
    X_tr, X_val = apply_target_encoding(X_tr, X_val, y_tr, TARGET_ENCODE_COLS)

    # Scale
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)

    # Convert to tensors
    X_tr_tensor = torch.tensor(X_tr_scaled, dtype=torch.float32).to(device)
    y_tr_tensor = torch.tensor(y_tr.values, dtype=torch.float32).to(device)
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)

    # DataLoader
    train_dataset = TensorDataset(X_tr_tensor, y_tr_tensor)
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)

    # Model
    model = TabM.make(
        n_num_features=X_tr_scaled.shape[1],
        cat_cardinalities=None,
        d_out=1,
    ).to(device)

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=config['n_epochs'], eta_min=config['min_lr'])
    loss_fn = torch.nn.MSELoss()

    # Training loop with early stopping
    print(f"\n  {'Epoch':<8} {'Train Loss':<12} {'Val RMSE':<12} {'LR':<12}")
    print(f"  {'-'*44}")

    best_val_rmse = float('inf')
    best_model_state = None
    patience_counter = 0

    for epoch in range(config['n_epochs']):
        torch.cuda.empty_cache()

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()

        # Validate every epoch for early stopping
        _, val_rmse = validate(model, X_val_tensor, y_val, config['batch_size'], device)
        lr = scheduler.get_last_lr()[0]

        # Check for improvement
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            marker = " *"
        else:
            patience_counter += 1
            marker = ""

        # Print periodically
        if (epoch + 1) % config['print_every'] == 0 or epoch == config['n_epochs'] - 1 or marker:
            print(f"  {epoch+1:<8} {train_loss:<12.4f} {val_rmse:<12.4f} {lr:<12.6f}{marker}")

        # Early stopping
        if patience_counter >= config['patience']:
            print(f"  Early stopping at epoch {epoch+1} (no improvement for {config['patience']} epochs)")
            break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})

    # Final validation with best model
    fold_preds, fold_rmse = validate(model, X_val_tensor, y_val, config['batch_size'], device)

    print(f"\n  Final Fold {fold + 1} RMSE: {fold_rmse:.4f}")

    torch.cuda.empty_cache()

    return fold_preds, fold_rmse


def train_final_model(X_train_encoded, X_test_encoded, y_train, device, config):
    """Train final model on all data and generate test predictions."""
    print(f"\n{'=' * 60}")
    print("TRAINING FINAL MODEL ON ALL DATA")
    print(f"{'=' * 60}")

    # Target encode using full training data
    X_train_final = X_train_encoded.copy()
    X_test_final = X_test_encoded.copy()

    for col in TARGET_ENCODE_COLS:
        means = y_train.groupby(X_train_final[col]).mean()
        X_train_final[f"{col}_target_enc"] = X_train_final[col].map(means).astype('float64')
        X_test_final[f"{col}_target_enc"] = X_test_final[col].map(means).fillna(y_train.mean()).astype('float64')

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_final)
    X_test_scaled = scaler.transform(X_test_final)

    # Tensors
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

    # DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)

    # Model
    model = TabM.make(
        n_num_features=X_train_scaled.shape[1],
        cat_cardinalities=None,
        d_out=1,
    ).to(device)

    # Optimizer and scheduler - use fewer epochs based on CV early stopping
    # Train for ~20 epochs since CV shows best results around epoch 15
    final_epochs = 25
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=final_epochs, eta_min=config['min_lr'])
    loss_fn = torch.nn.MSELoss()

    # Training with progress bar
    print(f"\n  Training for {final_epochs} epochs (based on CV early stopping)")
    print(f"\n  {'Epoch':<8} {'Train Loss':<12} {'LR':<12}")
    print(f"  {'-'*32}")

    for epoch in range(final_epochs):
        torch.cuda.empty_cache()
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()

        if (epoch + 1) % config['print_every'] == 0 or epoch == final_epochs - 1:
            lr = scheduler.get_last_lr()[0]
            print(f"  {epoch+1:<8} {train_loss:<12.4f} {lr:<12.6f}")

    # Generate test predictions
    print("\nGenerating test predictions...")
    model.eval()
    test_preds = []

    with torch.no_grad():
        for i in tqdm(range(0, len(X_test_tensor), config['batch_size']), desc="  Predicting"):
            X_batch = X_test_tensor[i:i+config['batch_size']]
            output = model(X_batch)
            batch_preds = output.mean(dim=1).squeeze().cpu().numpy()
            test_preds.append(batch_preds)

    test_preds = np.concatenate(test_preds)

    print(f"  Test predictions shape: {test_preds.shape}")
    print(f"  Test predictions range: {test_preds.min():.2f} - {test_preds.max():.2f}")

    return test_preds


def main():
    """Main training function."""
    start_time = time.time()

    print_config()

    device = torch.device(CONFIG['device'])
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load and preprocess
    train_df, test_df = load_and_preprocess_data()
    X_train_encoded, X_test_encoded, y_train = encode_features(train_df, test_df)

    # Initialize OOF array
    oof_tabm = np.zeros(len(X_train_encoded))
    fold_rmses = []

    # CV loop
    cv = KFold(n_splits=CONFIG['n_splits'], shuffle=True, random_state=CONFIG['random_state'])

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train_encoded)):
        fold_preds, fold_rmse = train_fold(
            fold, train_idx, val_idx,
            X_train_encoded, y_train,
            device, CONFIG
        )
        oof_tabm[val_idx] = fold_preds
        fold_rmses.append(fold_rmse)

    # Overall OOF RMSE
    oof_rmse = np.sqrt(mean_squared_error(y_train, oof_tabm))

    print(f"\n{'=' * 60}")
    print("CV RESULTS SUMMARY")
    print(f"{'=' * 60}")
    for i, rmse in enumerate(fold_rmses):
        print(f"  Fold {i+1}: {rmse:.4f}")
    print(f"  {'─' * 20}")
    print(f"  Mean:   {np.mean(fold_rmses):.4f} (+/- {np.std(fold_rmses):.4f})")
    print(f"  OOF:    {oof_rmse:.4f}")
    print(f"{'=' * 60}")

    # Save OOF
    np.save('./OOF/oof_tabm.npy', oof_tabm)
    print(f"\nSaved OOF predictions to ./OOF/oof_tabm.npy")

    # Train final model and get test predictions
    test_preds = train_final_model(X_train_encoded, X_test_encoded, y_train, device, CONFIG)

    # Save test predictions
    np.save('./OOF/test_preds_tabm.npy', test_preds)
    print(f"Saved test predictions to ./OOF/test_preds_tabm.npy")

    # Total time
    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"Total training time: {elapsed/60:.1f} minutes")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
