import torch, torch.nn as nn, torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch_geometric.nn import GCNConv, TAGConv, GraphConv, global_mean_pool

def dist2d(a, b):
    return torch.linalg.norm(a - b, dim=-1)

class GNNModule(LightningModule):
    def __init__(self, out_dim=2, modeType='TAGConv', in_features=20,
                 conv_out=(64,128,64), learning_rate=1e-3, weight_decay=1e-4, drop=0.3):
        super().__init__()
        self.save_hyperparameters()
        conv_map = {'GCNConv': GCNConv, 'TAGConv': TAGConv, 'GraphConv': GraphConv}
        if modeType not in conv_map: raise ValueError(f"modeType must be {list(conv_map)}")
        C = conv_map[modeType]

        c1,c2,c3 = conv_out
        self.conv1, self.bn1 = C(in_features,c1), nn.BatchNorm1d(c1)
        self.conv2, self.bn2 = C(c1,c2), nn.BatchNorm1d(c2)
        self.conv3, self.bn3 = C(c2,c3), nn.BatchNorm1d(c3)
        self.drop = nn.Dropout(drop)
        self.fc   = nn.Linear(c3, out_dim)
        self.loss_fn = nn.SmoothL1Loss()   # Huber loss

    def forward(self, batch):
        x, ei, b = batch.x, batch.edge_index, batch.batch
        x = F.relu(self.bn1(self.conv1(x, ei)))
        x = F.relu(self.bn2(self.conv2(x, ei)))
        x = F.relu(self.bn3(self.conv3(x, ei)))
        x = self.drop(x)
        x = global_mean_pool(x, b)     # 图级
        return self.fc(x)              # [B,2]

    # ---- steps with useful metrics ----
    def _step(self, batch, stage):
        pred = self(batch)
        y = batch.y
        loss = self.loss_fn(pred, y)
        e2d = dist2d(pred, y)                          # [B]
        p2m = (e2d <= 2.0).float().mean()              # P@2m
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=True)
        self.log(f'{stage}_mae2d', e2d.mean(), on_epoch=True, prog_bar=(stage!='train'))
        self.log(f'{stage}_p@2m', p2m, on_epoch=True, prog_bar=(stage!='train'))
        return loss

    def training_step(self, batch, _):   return self._step(batch, 'train')
    def validation_step(self, batch, _): self._step(batch, 'val')
    def test_step(self, batch, _):       self._step(batch, 'test')

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate,
                               weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'monitor': 'val_loss'}}



