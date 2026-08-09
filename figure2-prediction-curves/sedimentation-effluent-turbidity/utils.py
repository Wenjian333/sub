"""
Helper functions.

@author Zhenye Na 05/21/2018
@modified 11/05/2019

References:
    [1] Yao Qin, Dongjin Song, Haifeng Chen, Wei Cheng, Guofei Jiang, Garrison W. Cottrell.
        "A Dual-Stage Attention-Based Recurrent Neural Network for Time Series Prediction"
        arXiv preprint arXiv:1704.02971 (2017).
    [2] Chandler Zuo. "A PyTorch Example to Use RNN for Financial Prediction" (2017).
"""

import numpy as np
import pandas as pd


def read_data(input_path, rowlimit=None):
    """
    Read the data for sedimentation effluent turbidity prediction.

    Args:
        input_path (str): path to the dataset.
        rowlimit (int, optional): optional number of rows to read.

    Returns:
        X (np.ndarray): features.
        y (np.ndarray): ground truth.

    """
    df = pd.read_csv(input_path, nrows=rowlimit)
    X = df.loc[:, [x for x in df.columns.tolist() if x != 'cdccszd_2_1']].to_numpy()
    y = np.array(df.cdccszd_2_1)

    return X, y
