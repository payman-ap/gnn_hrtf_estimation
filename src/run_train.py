import sys
import os
# Go up 2 levels: from /GNN/src to /GNN
project_root = os.path.abspath(os.path.join(os.getcwd()))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print("Project root added to sys.path:", project_root)

import argparse
import yaml
from torch_geometric.loader import DataLoader
import torch
from src.data.prepare_data import build_subject_entries
from src.data.mesh_dataset import MeshDataset
from src.models.gnn_model import MeshEncoder
from src.train import train_epoch, validate
from src.utils import set_seed, get_device




def main(cfg):
    set_seed(cfg.get('seed', 42))
    device = get_device(cfg.get('use_cuda', False))

    # -------------------------------------------------------
    # 1. Build subject entries
    # -------------------------------------------------------
    entries = build_subject_entries(cfg['data_root'])

    # -------------------------------------------------------
    # 2. Train/validation split
    # -------------------------------------------------------
    split = int(len(entries) * (1 - cfg['val_fraction']))
    train_entries = entries[:split]
    val_entries = entries[split:]

    train_ds = MeshDataset(train_entries, normalize=cfg.get('normalize', True))
    val_ds   = MeshDataset(val_entries,   normalize=cfg.get('normalize', True))

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'], shuffle=False)

    # -------------------------------------------------------
    # 3. Infer input/output dimensions
    # -------------------------------------------------------
    sample = train_ds[0]
    num_features = sample.x.shape[1]
    output_dim   = sample.y.shape[1]

    # -------------------------------------------------------
    # 4. Initialize model and optimizer
    # -------------------------------------------------------
    model = MeshEncoder(
        in_channels=num_features,
        hidden_channels=cfg['hidden_channels'],
        latent_dim=cfg['latent_dim'],
        output_dim=output_dim,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg['lr'],
        weight_decay=cfg['weight_decay']
    )

    criterion = torch.nn.MSELoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.7,
        patience=cfg.get('patience', 10)
    )

    # -------------------------------------------------------
    # 5. Training loop
    # -------------------------------------------------------
    for epoch in range(1, cfg['epochs'] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss   = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        print(f"Epoch {epoch:03d} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

    # -------------------------------------------------------
    # 6. Save final model
    # -------------------------------------------------------
    save_path = cfg.get('save_path', 'model_final_test.pt')
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model saved to: {save_path}")




if __name__ == "__main__":
    cfg = {
        "data_root": "./notebooks/data_mesh",
        "val_fraction": 0.1,
        "batch_size": 8,
        "lr": 0.0003,
        "weight_decay": 0.0001,
        "epochs": 2,
        "patience": 10,
        "hidden_channels": 128,
        "latent_dim": 64,
        "normalize": True,
        "use_cuda": False,
        "seed": 42,
        "save_path": "model_final.pt",
    }
    main(cfg)
