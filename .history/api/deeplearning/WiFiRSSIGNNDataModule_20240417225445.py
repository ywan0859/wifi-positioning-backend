import sqlite3
import torch
# from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningDataModule
from torch_geometric.data import Data,Dataset as GeoDataset,Batch
from torch_geometric.utils import to_undirected
import math
from torch_geometric.loader import DataLoader  as GeoDataLoader
from collections import defaultdict
import torch_geometric.transforms as T
import numpy as np

transform = T.Compose([
    T.NormalizeFeatures(),
    T.ToUndirected()
])

class WiFiRSSIGNNDataModule(LightningDataModule):
    def __init__(self, batch_size=32, num_workers=4, db_path='path_to_your_database.db',rssi_threshold=10, transform=None):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.db_path = db_path
        self.rssi_threshold = rssi_threshold
        # self.setup()
        self.unique_bssids = self.fetch_unique_bssids()
        self.num_aps = len(self.unique_bssids)

    def setup(self, stage=None):
        # 0 = training, 1 = validation, 2 = test
        self.train_dataset = self.get_dataset(0)
        self.val_dataset = self.get_dataset(1)
        self.test_dataset = self.get_dataset(2)
        print("Train dataset size: ", len(self.train_dataset))
        print("Validation dataset size: ", len(self.val_dataset))
        print("Test dataset size: ", len(self.test_dataset))

    def get_dataset(self, data_type):
        if data_type not in [0, 1, 2]:
            raise ValueError('dataType should be 0 or 1 or 2')
        data = self.fetch_wifi_data(data_type)
        edge_index, edge_attr = self.graph_creator(data)
        # dataset = WiFiRSSIGNNDataset(data, edge_index, edge_attr,unique_bssids, transform=transform)
        dataset = self.fingerprint_vectors_to_dataset(data, edge_index, edge_attr)
        return dataset
    
    def fetch_wifi_data(self, data_type):
        print('db_path',self.db_path)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('''
            SELECT bssid, rssi, x, y FROM api_wifidata WHERE data_type=?
        ''', (data_type,))
        rows = cursor.fetchall()
        data = [dict(row) for row in rows]
        cursor.close()
        conn.close()
        return data
    
        # 所有bssid的唯一值
    def fetch_unique_bssids(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('SELECT DISTINCT bssid FROM api_wifidata ORDER BY bssid')

        rows = cursor.fetchall()
        unique_bssids = [row['bssid'] for row in rows]

        cursor.close()
        conn.close()

        return sorted(unique_bssids)
    
    def calculate_average_rssi(self, data):
        rssi_values = defaultdict(lambda: defaultdict(list))
        for entry in data:
            rssi_values[(entry['x'], entry['y'])][entry['bssid']].append(entry['rssi'])
        average_rssi = {}
        for location, bssids in rssi_values.items():
            average_rssi[location] = {bssid: sum(values) / len(values) for bssid, values in bssids.items()}
        return average_rssi

    def generate_fingerprint_vector(self, average_rssi):
        fingerprint_vectors = {}
        bssid_index = {bssid: i for i, bssid in enumerate(self.unique_bssids)}
        for location, bssid_rssis in average_rssi.items():
            vector = [0] * len(self.unique_bssids)
            for bssid, rssi in bssid_rssis.items():
                vector[bssid_index[bssid]] = rssi
            fingerprint_vectors[location] = vector
        return fingerprint_vectors


    def create_graph(self, fingerprint_vectors):
        locations = list(fingerprint_vectors.keys())
        x = torch.tensor([fingerprint_vectors[loc] for loc in locations], dtype=torch.float)
        y = torch.tensor([[loc[0], loc[1]] for loc in locations], dtype=torch.float)
        edge_index = []
        edge_attr = []

        for i in range(len(locations)):
            for j in range(i + 1, len(locations)):
                distance = np.linalg.norm(np.array(locations[i]) - np.array(locations[j]))
                if distance < self.distance_threshold:
                    edge_index.append([i, j])
                    edge_index.append([j, i])
                    edge_attr.append([distance])
                    edge_attr.append([distance])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        data = Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr)
        return data

    def graph_creator(self, data):
        edge_index_first_row = []
        edge_index_second_row = []
        edge_attr = []
        

        # 使用defaultdict来处理可能未记录的bssid的情况
        bssid_rssi = defaultdict(list)
        for bssid in self.unique_bssids:
            bssid_rssi[bssid] = []  # 初始化所有bssid的RSSI列表为空列表

        for entry in data:
            bssid_rssi[entry['bssid']].append(entry['rssi'])

        # 计算每个bssid的平均RSSI，没有数据的bssid将使用0作为默认RSSI值
        avg_rssi = {}
        for bssid, rssis in bssid_rssi.items():
            if rssis:
                avg_rssi[bssid] = sum(rssis) / len(rssis)
            else:
                avg_rssi[bssid] = 0  # 没有数据的bssid使用0作为默认平均RSSI

        # 根据RSSI相似性连接节点
        for i, bssid1 in enumerate(self.unique_bssids):
            for j, bssid2 in enumerate(self.unique_bssids):
                if i < j:  # 确保每对只考虑一次
                    rssi_diff = abs(avg_rssi[bssid1] - avg_rssi[bssid2])
                    # 如果都是0，我们不需要连接这两个节点
                    if avg_rssi[bssid1] == 0 or avg_rssi[bssid2] == 0:
                        continue
                    if rssi_diff <= self.rssi_threshold:
                        edge_index_first_row.append(i)
                        edge_index_second_row.append(j)
                        edge_attr.append([rssi_diff])

        edge_index = torch.tensor([edge_index_first_row, edge_index_second_row], dtype=torch.long)
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        edge_index, edge_attr = to_undirected(edge_index, edge_attr, reduce="mean")

            # 确保num_aps足够大，以覆盖edge_index中的索引
        if self.num_aps  < max(edge_index_first_row + edge_index_second_row, default=0) + 1:
            raise ValueError("num_aps is too small to cover all indices in edge_index.")
        return edge_index, edge_attr


    def fingerprint_vectors_to_dataset(self, data, edge_index, edge_attr):
        dataset = []
        num_nodes = len(self.unique_bssids)
        for entry in data:
            x, y, bssid, rssi = entry['x'], entry['y'], entry['bssid'], entry['rssi']
            rssi_vector = []
            if bssid in self.unique_bssids:
                bssid_label = self.label_encoder.transform([bssid])[0]  # 转换当前 BSSID
                rssi_vector.append([bssid_label])   
            print('rssi_vector:',rssi_vector)
            data_point = Data(x=torch.tensor([rssi_vector], dtype=torch.float32), y=torch.tensor([x, y], dtype=torch.float32), edge_index=edge_index, edge_attr=edge_attr)
            dataset.append(data_point)
        return dataset

    def train_dataloader(self):
        return GeoDataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True,persistent_workers=True)

    def val_dataloader(self):
        return GeoDataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False,persistent_workers=True)

    def test_dataloader(self):
        return GeoDataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False,persistent_workers=True)
    

class WiFiRSSIGNNDataset(GeoDataset):
    def __init__(self, data, edge_index, edge_attr,unique_bssids, transform=None):
        self.data = data
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.unique_bssids = unique_bssids
        self.transform = transform

    def len(self):
        return len(self.data)
    def indices(self):
        return range(len(self.data))

    def get(self, idx):
        x, y, bssid, rssi = self.data[idx]['x'], self.data[idx]['y'], self.data[idx]['bssid'], self.data[idx]['rssi']
        rssi_vector = [0] * len(self.unique_bssids)
        rssi_vector[self.unique_bssids.index(bssid)] = rssi
        return Data(x=torch.tensor([rssi_vector], dtype=torch.float32), y=torch.tensor([x, y], dtype=torch.float32), edge_index=self.edge_index, edge_attr=self.edge_attr)



