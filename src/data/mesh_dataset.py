import os
import pickle
import torch
import numpy as np
from scipy.io import loadmat
from torch_geometric.data import Data, Dataset

class MeshDataset(Dataset):
    """
    A consistent dataset class that:
    - receives a list of dictionaries containing subject file paths
    - loads only the needed files in __getitem__
    - parses, normalizes, and returns a PyG Data object
    """

    def __init__(self, entries, normalize=True, transform=None):
        """
        entries: list of dicts each with
            { "subj": ..., "pkl": ..., "mat": ..., "ply": ... }
        """
        self.entries = entries
        self.normalize = normalize
        self.transform = transform
        self.norm_stats = {}

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        subj = entry["subj"]

        # ----- Load PKL -----
        with open(entry["pkl"], "rb") as f:
            data = pickle.load(f)

        x_keys = [
            'one_ring_neighbors',
            'one_ring_face_normals',
            'one_ring_gaussian_curvatures',
            'one_ring_points_normals',
            'one_ring_angle'
        ]

        x_np = np.hstack([data[k] for k in x_keys])
        x = torch.tensor(x_np, dtype=torch.float)

        # ----- Edge index -----
        nbrs = data["one_ring_neighbors"]
        edges = [
            [i, nbrs[i, j]]
            for i in range(nbrs.shape[0])
            for j in range(nbrs.shape[1])
            if nbrs[i, j] > i
        ]
        edge_index = torch.tensor(edges, dtype=torch.long).t()

        # ----- Load MAT target -----
        mat_data = loadmat(entry["mat"])
        ir = mat_data["IR"][:, 0, :]     # shape [19, 256]
        y = torch.tensor(ir.flatten(), dtype=torch.float).unsqueeze(0)

        # ----- Normalize -----
        if self.normalize:
            x = (x - x.mean(0)) / (x.std(0) + 1e-8)
            y_mean, y_std = y.mean(), y.std()
            y = (y - y_mean) / (y_std + 1e-8)
            self.norm_stats[subj] = (y_mean, y_std)

        batch = torch.zeros(x.size(0), dtype=torch.long)

        data_obj = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            batch=batch,
            subj=subj,
        )

        if self.transform:
            data_obj = self.transform(data_obj)

        return data_obj
