import torch
import matplotlib.pyplot as plt




def plot_subject_prediction(model, dataset, device, subj_index=0, source_idx=10):
    model.eval()
    data = dataset[subj_index]
    subj = data.subj
    with torch.no_grad():
        batch = data.to(device)
        pred = model(batch.x, batch.edge_index, batch.batch)


    # fetch normalization stats
    if subj in dataset.norm_stats:
        y_mean, y_std = dataset.norm_stats[subj]
    else:
        y_mean = torch.tensor(0.0)
        y_std = torch.tensor(1.0)


    pred_denorm = (pred * y_std) + y_mean
    true_denorm = (data.y * y_std) + y_mean


    ir_true = true_denorm.view(19, -1).cpu().numpy()
    ir_pred = pred_denorm.view(19, -1).cpu().numpy()


    plt.figure(figsize=(8, 4))
    plt.plot(ir_true[source_idx, :], label='Original')
    plt.plot(ir_pred[source_idx, :], label='Reconstructed', linestyle='--')
    plt.title(f'Subject {subj} source {source_idx}')
    plt.legend()
    plt.show()



# import torch
# from torch_geometric.loader import DataLoader
# from data.mesh_dataset import MeshDataset
# from models.gnn_model import SimpleGNN

# # Load dataset
# dataset = MeshDataset(root='data/raw')
# dataloader = DataLoader(dataset, batch_size=1)

# # Device
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # Initialize model
# model = SimpleGNN(in_channels=3, hidden_channels=16, out_channels=1).to(device)

# # Load saved weights
# model.load_state_dict(torch.load("saved_models/gnn_model.pth", map_location=device))
# model.eval()

# # Evaluation loop
# with torch.no_grad():
#     for i, data in enumerate(dataloader):
#         data = data.to(device)
#         out = model(data)
#         print(f"Sample {i}: Predicted = {out.item()}, Target = {data.y.item()}")
