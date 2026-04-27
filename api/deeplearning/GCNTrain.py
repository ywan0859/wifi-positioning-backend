import torch
from torch_geometric.data import Data
from gnn_model import WiFiGNN
from dataPreprocessing import load_and_preprocess_data

#
X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data('wifi_rss_data.csv')

#
def create_graph_data(X, y):
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    data = Data(x=torch.tensor(X, dtype=torch.float), edge_index=edge_index, y=torch.tensor(y, dtype=torch.float))
    return data

train_data = create_graph_data(X_train, y_train)
test_data = create_graph_data(X_test, y_test)

#
model = WiFiGNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.MSELoss()

#
for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    output = model(train_data)
    loss = criterion(output, train_data.y)
    loss.backward()
    optimizer.step()
    print(f'Epoch {epoch+1}, Loss: {loss.item()}')

#
torch.save(model.state_dict(), 'gnn_model.pth')
