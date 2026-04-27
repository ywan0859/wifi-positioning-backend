import argparse
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping,LearningRateMonitor
# if train remove the . 
from api.deeplearning.WiFiRSSICNNModel import WiFiRSSICNNModel
from api.deeplearning.WiFiRSSIDataModule import WiFiRSSIDataModule
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import os


def train_model(args):
    # Load the data
    data_module = WiFiRSSIDataModule(batch_size=args.batch_size, num_workers=args.num_workers)
    # model
    model = WiFiRSSICNNModel(
        output_size=2,
        learning_rate=args.learning_rate
    )
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        dirpath='./checkpoints',
        filename='wifi-rssi-{epoch:02d}-{val_loss:.2f}',
        save_top_k=1,
        mode='min',
        save_last=True
    )
    # Early stopping
    early_stopping = EarlyStopping(
        monitor='val_loss',
        min_delta=0.001,
        patience=10,
        verbose=True
    )

    lr_monitor = LearningRateMonitor(logging_interval='epoch')


    logger = TensorBoardLogger(
        save_dir="./logs",
        name="wifi-rssi-positioning"
    )

    # Check if GPU is available and set the accelerator accordingly
    accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1 if accelerator == 'gpu' else None,
        max_epochs=args.max_epochs,
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
        logger=logger
    )

    trainer.fit(model, data_module)

    return model



def predict( model_path, X_pred):
    # Check if GPU is available
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Load the trained model
    model = WiFiRSSICNNModel(
        output_size=2
       
    )
    model.load_state_dict(torch.load(model_path)['state_dict'])
    model.to(device)
    model.eval()

    X_pred_array = X_pred.to_numpy()


    X_pred = torch.tensor(X_pred_array, dtype=torch.float32).to(device)

    # Make predictions
    with torch.no_grad():
        y_pred = model(X_pred)
    return y_pred.detach().cpu().numpy()

def cnn_train(num_workers=3):
    # parser = argparse.ArgumentParser(description='WiFi RSSI Positioning')
    # parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    # parser.add_argument('--num_workers', type=int, default=4, help='Number of worker processes for data loading')
    # parser.add_argument('--hidden_size', type=int, default=256, help='Size of the hidden layer')
    # parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    # parser.add_argument('--max_epochs', type=int, default=100, help='Maximum number of epochs')
    # parser.add_argument('--runserver', type=str, default='runserver', help='ignore this argument')
    # parser.add_argument('--test', type=str, default='test', help='ignore this argument')
    # args = parser.parse_args()

    args = {
        'batch_size': 32,
        'num_workers': 3,
        'hidden_size': 256,
        'learning_rate': 1e-3,
        'max_epochs': 100
    }
    args = argparse.Namespace(**args)
    model = train_model(args)

# if __name__ == '__main__':
#     cnn_train()

    # # Prediction example
    # X_pred = create_prediction_vector(averaged_wifi_data, data_module.unique_bssids)
    # predictions = predict(args, model, X_pred)
    # print(predictions)