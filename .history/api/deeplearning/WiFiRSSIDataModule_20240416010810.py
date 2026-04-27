import os
import json
from collections import defaultdict
import torch
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningDataModule
from api.deeplearning.finger_data_process import  calculate_average_rssi, generate_fingerprint_vector
import sqlite3

class WiFiRSSIDataModule(LightningDataModule):
    def __init__(self, batch_size=32, num_workers=4,db_path='path_to_your_database.db'):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.db_path = db_path
        self.setup()

    def setup(self, stage=None):
        #  data type 0 = training, 1 = validation, 2 = test
        # Load and preprocess data
        self.train_dataset = self.get_dateset(data_type= 0)
        self.val_dataset = self.get_dateset(data_type = 1)
        self.test_dataset = self.get_dateset(data_type = 2)
        print("Train dataset size: ", len(self.train_dataset))
        print("Validation dataset size: ", len(self.val_dataset))
        print("Test dataset size: ", len(self.test_dataset))


    def get_dateset(self,data_type):
        if data_type not in [0,1,2]:
            raise ValueError('dataType should be 0 or 1 or 2')
        data = self.fetch_wifi_data(data_type)
        print(len(data))
        average_rssi = calculate_average_rssi(data)
        fingerprint_vectors, unique_bssids = generate_fingerprint_vector(data, average_rssi)
        self.dataset = self.fingerprint_vectors_to_dataset(fingerprint_vectors, unique_bssids)
        return self.dataset

    def read_json_file(self, file_path):
        with open(file_path, 'r') as file:
            return json.load(file)


    def fetch_wifi_data(self,data_type):
        # 数据库文件路径，需要根据实际情况进行调整
        
        # 连接数据库
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # 设置行工厂
        cursor = conn.cursor()
        
        # 执行 SQL 查询
        cursor.execute('''
            SELECT bssid, rssi, x, y FROM api_wifidata WHERE data_type=?
        ''', (data_type,))
        
        # 获取查询结果
        rows = cursor.fetchall()
         data = [dict(row) for row in rows]  # 将每行转换为字典
        
        # 关闭数据库连接
        cursor.close()
        conn.close()
        
        # 返回结果
        return rows


    def fingerprint_vectors_to_dataset(self, fingerprint_vectors, unique_bssids):
        # Convert fingerprint vectors to PyTorch Dataset
        data_rows = []
        for position, rssi_vector in fingerprint_vectors.items():
            x, y = position
            row = [x, y] + rssi_vector
            data_rows.append(row)

        dataset = WiFiRSSIDataset(data_rows, unique_bssids)
        return dataset

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True,persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False,persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False,persistent_workers=True)

class WiFiRSSIDataset(Dataset):
    def __init__(self, data_rows, unique_bssids):
        self.data = torch.tensor([row for row in data_rows], dtype=torch.float32)
        self.unique_bssids = unique_bssids

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx, 2:].clone()
        y = self.data[idx, :2].clone()
        return x, y