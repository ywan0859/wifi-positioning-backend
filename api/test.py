from api.deeplearning.finger_data_process import get_fingerprint,create_prediction_vector
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

df,unique_bssids =  get_fingerprint()

        # 分割数据集
X = df.drop(['x', 'y'], axis=1)
y = df[['x', 'y']]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


knn_param_grid = {'n_neighbors': range(1, 5), 'weights': ['uniform', 'distance']}
knn_grid_search = GridSearchCV(KNeighborsRegressor(), knn_param_grid, cv=5, scoring='neg_mean_squared_error')
# knn_grid_search.fit(X_train, y_train)

        # 训练随机森林模型
rf_param_grid = {'n_estimators': [5, 10, 20], 'max_features': ['auto', 'sqrt', 'log2']}
rf_grid_search = GridSearchCV(RandomForestRegressor(random_state=42), rf_param_grid, cv=5, scoring='neg_mean_squared_error')
# rf_grid_search.fit(X_train, y_train)


import pickle
import networkx as nx
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeFeatures
import numpy as np
from natsort import natsorted
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from torch_geometric.nn import GraphSAGE
from torch_geometric.utils.convert import from_networkx, to_networkx

training_file = "example_file.parquet"
df = pd.read_parquet(training_file, engine='fastparquet')
nodes_list_all_graph = natsorted(df['originNodeType'].append(df['destinationNodeType']).unique().tolist())

do_calculation = False
individual_graphs_data = []

if do_calculation:
    for k,v in df.groupby('graphId', sort=False):
        all_node_features = []
        all_node_labels = []
        all_edges_index = []
        
        G = nx.DiGraph()  # Create a new graph for this 'graphId'
        edges = [(src,
                  dst)
                 for src, dst in zip(v["originNodeType"].tolist(), v["destinationNodeType"].tolist())]
        G.add_edges_from(edges)
        
        nx.set_node_attributes(G,{n:{'label':n} for n in G.nodes()})
        G = from_networkx(G)
        graph = to_networkx(G)
        
        degree_centrality = nx.degree_centrality(graph)
        closeness_centrality = nx.closeness_centrality(graph)
        betweenness_centrality = nx.betweenness_centrality(graph)
        pagerank_centrality = nx.pagerank(graph)
        
        try:
            eigenvector_centrality = nx.eigenvector_centrality(graph, max_iter=10000)
        except nx.PowerIterationFailedConvergence:
            print("Convergence failed. Adjust algorithm parameters or check graph structure.")
        
        katz_centrality = nx.katz_centrality(graph)
        local_clustering_coefficient = nx.clustering(graph)
        node_degrees = dict(graph.degree())
        in_degrees = dict(graph.in_degree())
        out_degrees = dict(graph.out_degree())
        
        remaining_label = [item for item in nodes_list_all_graph if item not in G.label]
        for node_index, node_name in enumerate(G.label):
            features = [
                degree_centrality.get(node_index),
                closeness_centrality.get(node_index),
                betweenness_centrality.get(node_index),
                pagerank_centrality.get(node_index),
                eigenvector_centrality.get(node_index),
                katz_centrality.get(node_index),
                local_clustering_coefficient.get(node_index),
                node_degrees.get(node_index),
                in_degrees.get(node_index),
                out_degrees.get(node_index),
            ]
            all_node_features.append(features)
            all_node_labels.append(int(node_name[1:]))

        for remaining_node_name in remaining_label:
            all_node_features.append([0.0] * num_features)
            all_node_labels.append(int(remaining_node_name[1:]))
            
        
        x = torch.tensor(np.stack(all_node_features), dtype=torch.float)
        edge_index = G.edge_index
        y = torch.tensor(np.stack(all_node_labels), dtype=torch.long)
        dataset = Data(x=x, 
                       edge_index=edge_index, 
                       y=y)
        dataset.transform = NormalizeFeatures()
        
        individual_graphs_data.append(dataset)
        
    with open('individual_graphs.pkl', 'wb') as file:
        pickle.dump(individual_graphs_data, file)
    
num_classes = 40
num_features = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open('individual_graphs.pkl', 'rb') as file:
    individual_graphs_data = pickle.load(file)

# Splitting data into train and remaining data
train_dataset, remaining_data = train_test_split(individual_graphs_data, train_size=0.7, random_state=42)

# Splitting remaining data into validation and test
val_dataset, test_dataset = train_test_split(remaining_data, train_size=0.5, random_state=42)

print(f"Number of training samples: {len(train_dataset)}")
print(f"Number of validation samples: {len(val_dataset)}")
print(f"Number of test samples: {len(test_dataset)}")

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

model = GraphSAGE(in_channels=num_features, hidden_channels=16, out_channels=num_classes, num_layers=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

def train():
    model.train()
    running_loss = 0.0
    
    for data in train_loader:  # Iterate in batches over the training dataset.
         out = model(data.x, data.edge_index)  # Perform a single forward pass.
         loss = criterion(out, data.y)  # Compute the loss.
         loss.backward()  # Derive gradients.
         optimizer.step()  # Update parameters based on gradients.
         optimizer.zero_grad()  # Clear gradients.
         
         running_loss += loss.item()
    
    return running_loss / train_loader.__len__()

def test(loader):
     model.eval()

     correct = 0
     total = 0
     for data in loader:  # Iterate in batches over the training/test dataset.
         out = model(data.x, data.edge_index)  
         pred = out.argmax(dim=1)  # Use the class with highest probability.
         correct += int((pred == data.y).sum())  # Check against ground-truth labels.
         total += len(data.y)
     return correct / total  # Derive ratio of correct predictions.

best_val_acc = 0.0
best_model_state_dict = None
for epoch in range(1, 1001):
    loss = train()
    train_acc = test(train_loader)
    val_acc = test(val_loader)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_state_dict = model.state_dict()
    print(f'Epoch: {epoch:03d}, Train Loss: {loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')
    
if best_model_state_dict:
    torch.save(best_model_state_dict, 'best_model.pth')