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
from sklearn.preprocessing import LabelEncoder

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
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.unique_bssids)  # 先对所有唯一 BSSID 进行编码训练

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


    def graph_creator(self, data):
        edge_index_first_row = []
        edge_index_second_row = []
        edge_attr = []

        # 使用 defaultdict 来存储每个 (x, y) 位置的 BSSID 和其对应的 RSSI 值列表
        location_bssid_rssi = defaultdict(lambda: defaultdict(list))
        for entry in data:
            key = (entry['x'], entry['y'])  # 位置作为键
            location_bssid_rssi[key][entry['bssid']].append(entry['rssi'])

        # 计算每个位置每个 BSSID 的平均 RSSI
        avg_rssi = defaultdict(dict)
        for location, bssids in location_bssid_rssi.items():
            for bssid, rssis in bssids.items():
                avg_rssi[location][bssid] = sum(rssis) / len(rssis) if rssis else 0

        # 根据 RSSI 相似性连接节点，这里假设每个位置是一个节点
        locations = list(location_bssid_rssi.keys())
        for i, loc1 in enumerate(locations):
            for j, loc2 in enumerate(locations):
                if i < j:  # 避免重复计算
                    # 比较两个位置的所有 BSSID RSSI 平均值
                    common_bssids = set(avg_rssi[loc1].keys()).intersection(avg_rssi[loc2].keys())
                    if not common_bssids:
                        continue  # 如果没有共同的 BSSID，则跳过
                    # 计算 RSSI 差异的平均值
                    rssi_diffs = [abs(avg_rssi[loc1][bssid] - avg_rssi[loc2][bssid]) for bssid in common_bssids]
                    avg_rssi_diff = sum(rssi_diffs) / len(rssi_diffs)
                    if avg_rssi_diff <= self.rssi_threshold:
                        edge_index_first_row.append(i)
                        edge_index_second_row.append(j)
                        edge_attr.append([avg_rssi_diff])

        edge_index = torch.tensor([edge_index_first_row, edge_index_second_row], dtype=torch.long)
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        edge_index, edge_attr = to_undirected(edge_index, edge_attr, reduce="mean")

        # 确保 num_aps 足够大，以覆盖 edge_index 中的索引
        if self.num_aps < max(edge_index_first_row + edge_index_second_row, default=0) + 1:
            raise ValueError("num_aps is too small to cover all indices in edge_index.")
        return edge_index, edge_attr


    def fingerprint_vectors_to_dataset(self, data, edge_index, edge_attr):
        dataset = []
        location_bssid_rssi = defaultdict(lambda: defaultdict(list))
        
        # 收集每个位置的BSSID和RSSI值
        for entry in data:
            location_bssid_rssi[(entry['x'], entry['y'])][entry['bssid']].append(entry['rssi'])

        # 计算平均RSSI
        avg_rssi = {}
        for location, bssids in location_bssid_rssi.items():
            avg_rssi[location] = {bssid: sum(rssis) / len(rssis) for bssid, rssis in bssids.items()}

        # 为每个位置创建数据点
        for location, bssid_rssis in avg_rssi.items():
            rssi_vector = []
            # 确保向量是按照 unique_bssids 的顺序排列
            for bssid in self.unique_bssids:
                rssi_vector.append(bssid_rssis.get(bssid, 0))  # 使用0填充缺失的BSSID
            
            # 将特征向量和其他信息转换为torch.Tensor，并创建Data对象
            data_point = Data(
                x=torch.tensor([rssi_vector], dtype=torch.float32), 
                y=torch.tensor([location[0], location[1]], dtype=torch.float32),  # 假设y是位置
                edge_index=edge_index, 
                edge_attr=edge_attr
            )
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



