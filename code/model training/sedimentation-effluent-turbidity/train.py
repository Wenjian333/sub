import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import argparse
import numpy as np
import pandas as pd
from torch import nn
from torch import optim
import torch.nn.functional as F
import joblib
from torch.autograd import Variable
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from utils import *
from model import *


def parse_args():
    """Parse arguments."""
    # Parameters settings
    parser = argparse.ArgumentParser(description="PyTorch implementation of paper 'A Dual-Stage Attention-Based Recurrent Neural Network for Time Series Prediction'")

    # Dataset setting
    parser.add_argument('--dataroot', type=str, default=str(ROOT / 'data.csv'), help='path to dataset')
    parser.add_argument('--batchsize', type=int, default=64, help='input batch size [128]')

    # Encoder / Decoder parameters setting
    parser.add_argument('--nhidden_encoder', type=int, default=120, help='size of hidden states for the encoder')
    parser.add_argument('--nhidden_decoder', type=int, default=37, help='size of hidden states for the decoder')
    parser.add_argument('--ntimestep', type=int, default=10, help='the number of time steps in the window T [10]')

    # Training parameters setting
    parser.add_argument('--epochs', type=int, default=150, help='number of epochs to train [10, 200, 500]')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate [0.001] reduced by 0.1 after each 10000 iterations')

    # parse the arguments
    args = parser.parse_args()

    return args


def main():
    """Main pipeline of DA-RNN."""
    args = parse_args()

    # Read dataset
    print("==> Load dataset ...")
    X, y = read_data(args.dataroot)
    print(X.shape, y.shape)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)
    joblib.dump(scaler, ROOT / 'scaler.save')
    y_mean = np.mean(y[:int(len(y) * 0.7)])  # Training-set mean
    # Initialize model
    print("==> Initialize DA-RNN model ...")
    model = DA_RNN(
        X,
        y,
        args.ntimestep,
        args.nhidden_encoder,
        args.nhidden_decoder,
        args.batchsize,
        args.lr,
        args.epochs
    )

    # Train
    print("==> Start training ...")
    model.fit()
    torch.save(model, ROOT / 'model.pth')

    # Prediction
    # Prediction
    y_pred = model.test()
    y_true = model.y[model.train_timesteps:]

    # Restore values before centering.
    y_pred_original = y_pred + y_mean
    y_true_original = y_true + y_mean
    # MSE
    mse_original = np.mean((y_true_original - y_pred_original) ** 2)
    print(f"MSE on original-scale data: {mse_original:.4f}")

    # RMSE
    rmse_original = np.sqrt(mse_original)
    print(f"RMSE on original-scale data: {rmse_original:.4f}")

    # MAPE
    mape_original = np.mean(np.abs((y_true_original - y_pred_original) / y_true_original)) * 100
    print(f"MAPE on original-scale data: {mape_original:.2f}%")

    # R2
    r2_original = r2_score(y_true_original, y_pred_original)
    print(f"R² on original-scale data: {r2_original:.4f}")


if __name__ == '__main__':
    main()
