
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm




def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc='train', leave=False):
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)




def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(out, batch.y)
            total_loss += loss.item()
    return total_loss / len(loader)



# import torch
# from torch_geometric.loader import DataLoader
# from data.mesh_dataset import MeshDataset
# from models.gnn_model import SimpleGNN
# import os

# # Load dataset
# dataset = MeshDataset(root='data/raw')
# dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

# # Model, optimizer, loss
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# model = SimpleGNN(in_channels=3, hidden_channels=16, out_channels=1).to(device)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
# loss_fn = torch.nn.MSELoss()

# # Folder to save model
# os.makedirs("saved_models", exist_ok=True)
# model_path = "saved_models/gnn_model.pth"

# # Training loop
# for epoch in range(5):  # minimal epochs
#     model.train()
#     total_loss = 0
#     for data in data
#     loader:
#         data = data.to(device)
#         optimizer.zero_grad()
#         out = model(data)
#         loss = loss_fn(out, data.y)
#         loss.backward()
#         optimizer.step()
#         total_loss += loss.item()
#     print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")

# # Save the model
# torch.save(model.state_dict(), model_path)
# print(f"Model saved to {model_path}")
