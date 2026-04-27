


import argparse
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from api.deeplearning.WiFiRSSIGNNDataModule import WiFiRSSIGNNDataModule
from api.deeplearning.WIFIRSSIGNNModel import GNNModule
# from WiFiRSSIGNNDataModule import WiFiRSSIGNNDataModule
# from WIFIRSSIGNNModel import GNNModule
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import os
import os
os.environ['TORCH_USE_CUDA_DSA'] = "1"
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"



def train_model(args):

    
    # Load the data
    data_module = WiFiRSSIGNNDataModule(batch_size=args.batch_size, num_workers=args.num_workers, db_path=args.db_path,distance_threshold=args.distance_threshold)
    # print(len(data_module.train_dataset[0].edge_index[0]))
    # model
    model = GNNModule(
        num_classes=2,
        modeType= args.model_type,
        learning_rate=args.learning_rate,
        in_features= data_module.num_aps
        
    )

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        dirpath='./gnn_checkpoints',
        filename='wifi-rssi-gnn-{epoch:02d}-{val_loss:.2f}',
        save_top_k=1,
        mode='min',
        save_last=True
    )

    early_stopping = EarlyStopping(
        monitor='val_loss',
        min_delta=0.001,
        patience=20,
        verbose=True
    )

    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    logger = TensorBoardLogger(
        save_dir="./logs",
        name="wifi-rssi-positioning-gnn"
    )

    # Check if GPU is available and set the accelerator accordingly
    # accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    accelerator = 'cpu'
    trainer = pl.Trainer(
        accelerator=accelerator,
        # devices=1 if accelerator == 'gpu' else None,
        max_epochs=args.max_epochs,
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
        logger=logger
    )

    # Train the model
    trainer.fit(model, data_module)

    # Test the model
    trainer.test(model, data_module)

    return model

def predict( model_path, data,modeType='TAGConv'):
    # Check if GPU is available
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Load the trained model
    data_module = WiFiRSSIGNNDataModule(batch_size=1, num_workers=1, db_path=os.getcwd()+'/db.sqlite3',distance_threshold=4)
    model = GNNModule.load_from_checkpoint(checkpoint_path=model_path,strict=False, in_features= data_module.num_aps,modeType='TAGConv')

    # X_pred_array = X_pred.to_numpy()
    # accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    accelerator = 'cpu'
    trainer = pl.Trainer(
        accelerator=accelerator,
        # devices=1 if accelerator == 'gpu' else None
    
    )

    X_pred = data_module.deal_predict_data(data)
    y_pred = trainer.predict(model, X_pred)
    print('y_pred',y_pred)
    tensor_obj = y_pred[0]
    return tensor_obj.detach().cpu().numpy()

def gnn_train(num_workers=4):
    parser = argparse.ArgumentParser(description='WiFi RSSI Positioning GNN')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of worker processes for data loading')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--max_epochs', type=int, default=100, help='Maximum number of epochs')
    parser.add_argument('--db_path', type=str, default=os.getcwd()+'/db.sqlite3', help='Path to the SQLite database file')
    parser.add_argument('--distance_threshold', type=int, default=4, help='RSSI threshold for filtering out weak signals')
    #  TAGConv works best
    parser.add_argument('--model_type', type=str, default='TAGConv',choices=['GCNConv','TAGConv','GraphConv'] ,help='Type of GNN model to use. Choose from GCNConv, TAGConv, or GraphConv')
    args = parser.parse_args()
    model = train_model(args)

if __name__ == '__main__':
    gnn_train()
