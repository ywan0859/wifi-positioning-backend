import math
import sqlite3, torch, numpy as np
from collections import defaultdict
from pytorch_lightning import LightningDataModule
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
# from torch_geometric.nn import radius_graph
import torch_geometric.transforms as T
from torch_geometric.utils import add_self_loops

DEFAULT_RSSI = -100.0

class WiFiRSSIGNNDataModule(LightningDataModule):
    def __init__(self, batch_size=32, num_workers=4, db_path='db.sqlite3',
                 distance_threshold=6.0, transform=None, max_scans_per_location=None):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.db_path = db_path
        self.distance_threshold = float(distance_threshold)
        self.max_scans_per_location = max_scans_per_location
        self.transform = transform or T.Compose([
            T.ToUndirected(), T.AddSelfLoops(), T.NormalizeFeatures()
        ])

        self.unique_bssids = self.fetch_unique_bssids()
        self.bssid2idx = {b: i for i, b in enumerate(self.unique_bssids)}
        self.num_aps = len(self.unique_bssids)

    # -------- reading & preprocessing --------
    def fetch_unique_bssids(self):
        conn = sqlite3.connect(self.db_path); conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute('SELECT DISTINCT bssid FROM api_wifidata ORDER BY bssid')
        bssids = [r['bssid'] for r in cur.fetchall()]
        cur.close(); conn.close()
        return bssids

    def fetch_wifi_data(self, data_type):
        conn = sqlite3.connect(self.db_path); conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute('SELECT rowid AS row_no, bssid, rssi, x, y FROM api_wifidata WHERE data_type=? ORDER BY rowid', (data_type,))
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows

    def build_scan_samples(self, rows):
        grouped = defaultdict(lambda: defaultdict(list))
        for r in rows:
            loc = (float(r['x']), float(r['y']))
            grouped[loc][r['bssid']].append(float(r['rssi']))

        samples = []
        for loc, bssid_values in grouped.items():
            counts = sorted(len(values) for values in bssid_values.values())
            if not counts:
                continue

            scan_count = int(round(np.median(counts)))
            scan_count = max(scan_count, 1)
            if self.max_scans_per_location is not None:
                scan_count = min(scan_count, int(self.max_scans_per_location))

            scan_maps = [dict() for _ in range(scan_count)]
            for bssid, values in bssid_values.items():
                if len(values) <= scan_count:
                    for idx, value in enumerate(values):
                        scan_maps[idx][bssid] = value
                else:
                    chunk_size = len(values) / scan_count
                    for idx in range(scan_count):
                        start = int(math.floor(idx * chunk_size))
                        end = int(math.floor((idx + 1) * chunk_size))
                        chunk = values[start:max(end, start + 1)]
                        scan_maps[idx][bssid] = float(sum(chunk) / len(chunk))

            for scan_map in scan_maps:
                if scan_map:
                    samples.append((loc, scan_map))

        return samples

    def fp_vector(self, bssid_rssi_dict):
        v = [DEFAULT_RSSI] * self.num_aps
        for b, r in bssid_rssi_dict.items():
            if b in self.bssid2idx:
                v[self.bssid2idx[b]] = r
        return v

    def build_edge_index(self, pos):
        num_nodes = pos.size(0)
        if num_nodes <= 1:
            ei, _ = add_self_loops(torch.empty(2, 0, dtype=torch.long), num_nodes=num_nodes)
            return ei

        distances = torch.cdist(pos, pos, p=2)
        mask = (distances <= self.distance_threshold) & (~torch.eye(num_nodes, dtype=torch.bool))
        src, dst = mask.nonzero(as_tuple=True)

        if src.numel() == 0:
            k = min(3, num_nodes - 1)
            nearest = torch.topk(distances, k=k + 1, largest=False).indices[:, 1:]
            src = torch.arange(num_nodes, dtype=torch.long).repeat_interleave(k)
            dst = nearest.reshape(-1)

        edge_index = torch.stack([src, dst], dim=0)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        return edge_index

    def make_graph(self, samples):
        if len(samples) == 0:
            print("[ERROR] Empty graph detected!")
    # 构造一个dummy graph避免崩溃
            x = torch.zeros((1, self.num_aps), dtype=torch.float32)
            y = torch.zeros((1, 2), dtype=torch.float32)
            ei, _ = add_self_loops(torch.empty(2, 0, dtype=torch.long), num_nodes=1)
            return [Data(x=x, y=y, edge_index=ei)]

        print(f"[DEBUG] number of scan samples = {len(samples)}")
        x = torch.tensor([self.fp_vector(scan_map) for _, scan_map in samples], dtype=torch.float32)
        y = torch.tensor([loc for loc, _ in samples], dtype=torch.float32)  # 目标坐标
        pos = y.clone()
        ei = self.build_edge_index(pos)
        data = Data(x=x, y=y, pos=pos, edge_index=ei)
        if self.transform: data = self.transform(data)
        return [data]

    # def get_dataset(self, data_type):
    #     raw = self.fetch_wifi_data(data_type)
    #     avg = self.calculate_average_rssi(raw)
    #     fp_map = {loc: self.fp_vector(bssid_rssi) for loc, bssid_rssi in avg.items()}
    #     return self.make_graph(fp_map)
    def get_dataset(self, data_type):
        print(f"\n[DEBUG] loading data_type = {data_type}")
    
        raw = self.fetch_wifi_data(data_type)
        print(f"[DEBUG] raw rows = {len(raw)}")

        if len(raw) > 0:
            print("[DEBUG] first row =", raw[0])
        else:
            print("[DEBUG] No rows found for this data_type")

        samples = self.build_scan_samples(raw)
        print(f"[DEBUG] reconstructed scan samples = {len(samples)}")

        if len(samples) == 0:
            return []

        return self.make_graph(samples)

    # -------- PL hooks --------
    # def setup(self, stage=None):
    #     # if stage in (None, 'fit'):
    #     #     self.train_dataset = self.get_dataset(0)
    #     #     self.val_dataset   = self.get_dataset(1)
    #     if stage in (None, 'fit'):
    #         self.train_dataset = self.get_dataset(0)

    # # 如果val没有数据，就用train代替
    #         val_data = self.get_dataset(1)
    #         if len(val_data[0].x) == 0:
    #             print("[WARNING] val dataset empty, using train dataset instead")
    #             self.val_dataset = self.train_dataset
    #         else:
    #             self.val_dataset = val_data

    #     if stage in (None, 'test'):
    #         self.test_dataset  = self.get_dataset(2)
    #     print(f"[INFO] num_workers={self.num_workers}, persistent_workers={(self.num_workers > 0)}")
    #     print("DataModule using DB:", self.db_path)

    #     if hasattr(self, "train_dataset"):
    #         print("Train size:", len(self.train_dataset))
    #     if hasattr(self, "val_dataset"):
    #         print("Val size:", len(self.val_dataset))
    #     if hasattr(self, "test_dataset"):
    #         print("Test size:", len(self.test_dataset))
    def setup(self, stage=None):
        if stage in (None, 'fit'):
            self.train_dataset = self.get_dataset(0)

            val_data = self.get_dataset(1)
            if len(val_data) == 0 or len(val_data[0].x) == 0:
                print("[WARNING] val dataset empty, using train dataset instead")
                self.val_dataset = self.train_dataset
            else:
                self.val_dataset = val_data

        if stage in (None, 'test'):
            test_data = self.get_dataset(2)
            if len(test_data) == 0 or len(test_data[0].x) == 0:
                print("[WARNING] test dataset empty, using train dataset instead")
                self.test_dataset = self.train_dataset if hasattr(self, "train_dataset") else test_data
            else:
                self.test_dataset = test_data

        print(f"[INFO] num_workers={self.num_workers}, persistent_workers={(self.num_workers > 0)}")
        print("DataModule using DB:", self.db_path)

        if hasattr(self, "train_dataset"):
            print("Train size:", len(self.train_dataset))
        if hasattr(self, "val_dataset"):
            print("Val size:", len(self.val_dataset))
        if hasattr(self, "test_dataset"):
            print("Test size:", len(self.test_dataset))
    


    def train_dataloader(self):
        return GeoDataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            persistent_workers=(self.num_workers > 0)
        )

    def val_dataloader(self):
        return GeoDataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            persistent_workers=(self.num_workers > 0)
        )

    def test_dataloader(self):
        return GeoDataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            persistent_workers=(self.num_workers > 0)
        )


    # -------- predict pipeline --------
    def predict_dataloader_from_rows(self, rows):
        # rows: [{'bssid':..., 'rssi':..., 'x':..., 'y':...}, ...]  (x,y 可无)
        # 单图单节点 + 自环
        rssi_dict = defaultdict(list)
        for r in rows: rssi_dict[r['bssid']].append(float(r['rssi']))
        mean_dict = {b: sum(v)/len(v) for b, v in rssi_dict.items()}
        vec = self.fp_vector(mean_dict)
        x = torch.tensor([vec], dtype=torch.float32)
        y = torch.zeros(1,2, dtype=torch.float32)
        ei, _ = add_self_loops(torch.empty(2,0,dtype=torch.long), num_nodes=1)
        data = Data(x=x, y=y, edge_index=ei)
        if self.transform: data = self.transform(data)
        return GeoDataLoader([data], batch_size=1, num_workers=0, shuffle=False)
