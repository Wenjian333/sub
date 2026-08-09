"""
DA-RNN model architecture with storm-window weighted training.

Based on the original DA-RNN implementation, this version adds:
1. Sample weighting according to the maximum raw-water turbidity within each training window.
2. Adjustable storm weight and storm percentile threshold.
3. No change to inference / attention extraction interface.

@author
Modified for weighted storm-event training
"""

import matplotlib.pyplot as plt
import torch
import numpy as np

from torch import nn
from torch import optim
from torch.autograd import Variable
import torch.nn.functional as F


class Encoder(nn.Module):
    """encoder in DA_RNN."""

    def __init__(self, T,
                 input_size,
                 encoder_num_hidden,
                 parallel=False):
        """Initialize an encoder in DA_RNN."""
        super(Encoder, self).__init__()
        self.encoder_num_hidden = encoder_num_hidden
        self.input_size = input_size
        self.parallel = parallel
        self.T = T

        self.encoder_lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.encoder_num_hidden,
            num_layers=1
        )

        self.encoder_attn = nn.Linear(
            in_features=2 * self.encoder_num_hidden + self.T - 1,
            out_features=1
        )

    def forward(self, X, return_attn=False):
        X_tilde = Variable(X.data.new(
            X.size(0), self.T - 1, self.input_size).zero_())
        X_encoded = Variable(X.data.new(
            X.size(0), self.T - 1, self.encoder_num_hidden).zero_())
        attn_weights = Variable(X.data.new(
            X.size(0), self.T - 1, self.input_size).zero_())

        h_n = self._init_states(X)
        s_n = self._init_states(X)

        for t in range(self.T - 1):
            x = torch.cat((
                h_n.repeat(self.input_size, 1, 1).permute(1, 0, 2),
                s_n.repeat(self.input_size, 1, 1).permute(1, 0, 2),
                X.permute(0, 2, 1)
            ), dim=2)

            x = self.encoder_attn(
                x.view(-1, self.encoder_num_hidden * 2 + self.T - 1)
            )

            alpha = F.softmax(x.view(-1, self.input_size), dim=1)

            attn_weights[:, t, :] = alpha
            x_tilde = torch.mul(alpha, X[:, t, :])

            self.encoder_lstm.flatten_parameters()
            _, final_state = self.encoder_lstm(
                x_tilde.unsqueeze(0), (h_n, s_n))
            h_n = final_state[0]
            s_n = final_state[1]

            X_tilde[:, t, :] = x_tilde
            X_encoded[:, t, :] = h_n.squeeze(0)

        if return_attn:
            return X_tilde, X_encoded, attn_weights
        else:
            return X_tilde, X_encoded

    def _init_states(self, X):
        return Variable(X.data.new(1, X.size(0), self.encoder_num_hidden).zero_())


class Decoder(nn.Module):
    """decoder in DA_RNN."""

    def __init__(self, T, decoder_num_hidden, encoder_num_hidden):
        """Initialize a decoder in DA_RNN."""
        super(Decoder, self).__init__()
        self.decoder_num_hidden = decoder_num_hidden
        self.encoder_num_hidden = encoder_num_hidden
        self.T = T

        self.attn_layer = nn.Sequential(
            nn.Linear(2 * decoder_num_hidden +
                      encoder_num_hidden, encoder_num_hidden),
            nn.Tanh(),
            nn.Linear(encoder_num_hidden, 1)
        )
        self.lstm_layer = nn.LSTM(
            input_size=1,
            hidden_size=decoder_num_hidden
        )
        self.fc = nn.Linear(encoder_num_hidden + 1, 1)
        self.fc_final = nn.Linear(decoder_num_hidden + encoder_num_hidden, 1)

        self.fc.weight.data.normal_()

    def forward(self, X_encoded, y_prev):
        d_n = self._init_states(X_encoded)
        c_n = self._init_states(X_encoded)

        for t in range(self.T - 1):
            x = torch.cat((d_n.repeat(self.T - 1, 1, 1).permute(1, 0, 2),
                           c_n.repeat(self.T - 1, 1, 1).permute(1, 0, 2),
                           X_encoded), dim=2)

            beta = F.softmax(self.attn_layer(
                x.view(-1, 2 * self.decoder_num_hidden + self.encoder_num_hidden)
            ).view(-1, self.T - 1), dim=1)

            context = torch.bmm(beta.unsqueeze(1), X_encoded)[:, 0, :]

            if t < self.T - 1:
                y_tilde = self.fc(
                    torch.cat((context, y_prev[:, t].unsqueeze(1)), dim=1))

                self.lstm_layer.flatten_parameters()
                _, final_states = self.lstm_layer(
                    y_tilde.unsqueeze(0), (d_n, c_n))

                d_n = final_states[0]
                c_n = final_states[1]

        y_pred = self.fc_final(torch.cat((d_n[0], context), dim=1))
        return y_pred

    def _init_states(self, X):
        return Variable(X.data.new(1, X.size(0), self.decoder_num_hidden).zero_())


class DA_RNN(nn.Module):
    """Dual-Stage Attention-Based Recurrent Neural Network with weighted training."""

    def __init__(self, X, y, T,
                 encoder_num_hidden,
                 decoder_num_hidden,
                 batch_size,
                 learning_rate,
                 epochs,
                 parallel=False,
                 turbidity_col_idx=6,
                 storm_weight=3.0,
                 storm_percentile=85):
        """initialization."""
        super(DA_RNN, self).__init__()
        self.encoder_num_hidden = encoder_num_hidden
        self.decoder_num_hidden = decoder_num_hidden
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.parallel = parallel
        self.shuffle = False
        self.epochs = epochs
        self.T = T
        self.X = X
        self.y = y

        self.device = torch.device(
            'cuda:0' if torch.cuda.is_available() else 'cpu')

        self.Encoder = Encoder(input_size=X.shape[1],
                               encoder_num_hidden=encoder_num_hidden,
                               T=T).to(self.device)
        self.Decoder = Decoder(encoder_num_hidden=encoder_num_hidden,
                               decoder_num_hidden=decoder_num_hidden,
                               T=T).to(self.device)

        # Keep this criterion definition although the training loss is computed directly.
        self.criterion = nn.MSELoss()

        if self.parallel:
            self.encoder = nn.DataParallel(self.encoder)
            self.decoder = nn.DataParallel(self.decoder)

        self.encoder_optimizer = optim.Adam(
            params=filter(lambda p: p.requires_grad, self.Encoder.parameters()),
            lr=self.learning_rate
        )
        self.decoder_optimizer = optim.Adam(
            params=filter(lambda p: p.requires_grad, self.Decoder.parameters()),
            lr=self.learning_rate
        )

        self.train_timesteps = int(self.X.shape[0] * 0.7)
        self.y = self.y - np.mean(self.y[:self.train_timesteps])  # Centering
        self.input_size = self.X.shape[1]

        # High-turbidity window weighting parameters.
        self.turbidity_col_idx = turbidity_col_idx
        self.storm_weight = storm_weight
        self.storm_percentile = storm_percentile

        # Determine the threshold from the training-set turbidity distribution.
        train_turbidity = self.X[:self.train_timesteps, self.turbidity_col_idx]
        self.storm_threshold = np.percentile(train_turbidity, self.storm_percentile)

        print("==> Weighted training is enabled")
        print(f"turbidity_col_idx = {self.turbidity_col_idx}")
        print(f"storm_weight = {self.storm_weight}")
        print(f"storm_percentile = {self.storm_percentile}")
        print(f"storm_threshold (scaled) = {self.storm_threshold:.6f}")

    def _compute_sample_weights(self, X):
        """
        Assign weights according to the maximum turbidity in each sample window.
        X shape: (batch_size, T-1, input_size)
        return: (batch_size,)
        """
        turbidity_window = X[:, :, self.turbidity_col_idx]
        turbidity_max = np.max(turbidity_window, axis=1)

        weights = np.ones(len(turbidity_max), dtype=np.float32)
        weights[turbidity_max >= self.storm_threshold] = self.storm_weight
        return weights

    def fit(self):
        """Training process."""
        iter_per_epoch = int(
            np.ceil(self.train_timesteps * 1. / self.batch_size))
        self.iter_losses = np.zeros(self.epochs * iter_per_epoch)
        self.epoch_losses = np.zeros(self.epochs)

        n_iter = 0

        for epoch in range(self.epochs):
            if self.shuffle:
                ref_idx = np.random.permutation(self.train_timesteps - self.T)
            else:
                ref_idx = np.array(range(self.train_timesteps - self.T))

            idx = 0

            while idx < self.train_timesteps:
                indices = ref_idx[idx:(idx + self.batch_size)]

                x = np.zeros((len(indices), self.T - 1, self.input_size))
                y_prev = np.zeros((len(indices), self.T - 1))
                y_gt = self.y[indices + self.T]

                for bs in range(len(indices)):
                    x[bs, :, :] = self.X[indices[bs]:(indices[bs] + self.T - 1), :]
                    y_prev[bs, :] = self.y[indices[bs]:(indices[bs] + self.T - 1)]

                loss = self.train_forward(x, y_prev, y_gt)

                self.iter_losses[int(
                    epoch * iter_per_epoch + idx / self.batch_size)] = loss

                idx += self.batch_size
                n_iter += 1

                if n_iter % 10000 == 0 and n_iter != 0:
                    for param_group in self.encoder_optimizer.param_groups:
                        param_group['lr'] = param_group['lr'] * 0.9
                    for param_group in self.decoder_optimizer.param_groups:
                        param_group['lr'] = param_group['lr'] * 0.9

                self.epoch_losses[epoch] = np.mean(
                    self.iter_losses[range(epoch * iter_per_epoch,
                                           (epoch + 1) * iter_per_epoch)]
                )

            if epoch % 10 == 0:
                print(f"Epoch {epoch}, loss={self.epoch_losses[epoch]:.6f}")

    def train_forward(self, X, y_prev, y_gt):
        """Forward pass with storm-window weighting."""
        self.encoder_optimizer.zero_grad()
        self.decoder_optimizer.zero_grad()

        X_tensor = Variable(torch.from_numpy(X).type(torch.FloatTensor).to(self.device))
        y_prev_tensor = Variable(torch.from_numpy(y_prev).type(torch.FloatTensor).to(self.device))
        y_true = Variable(torch.from_numpy(y_gt).type(torch.FloatTensor).to(self.device)).view(-1, 1)

        _, input_encoded = self.Encoder(X_tensor)
        y_pred = self.Decoder(input_encoded, y_prev_tensor)

        # Sample weights.
        sample_weights = self._compute_sample_weights(X)
        sample_weights = torch.from_numpy(sample_weights).type(torch.FloatTensor).to(self.device).view(-1, 1)

        # Sample-wise weighted MSE.
        loss_per_sample = (y_pred - y_true) ** 2
        loss = torch.mean(sample_weights * loss_per_sample)

        loss.backward()

        self.encoder_optimizer.step()
        self.decoder_optimizer.step()

        return loss.item()

    def test(self, on_train=False, return_attn=False):
        """Prediction.

        Args:
            on_train: whether to predict on training set
            return_attn: whether to return input attention weights
        """
        if on_train:
            y_pred = np.zeros(self.train_timesteps - self.T + 1)
        else:
            y_pred = np.zeros(self.X.shape[0] - self.train_timesteps)

        all_attn = [] if return_attn else None

        i = 0
        while i < len(y_pred):
            batch_idx = np.array(range(len(y_pred)))[i: (i + self.batch_size)]
            X = np.zeros((len(batch_idx), self.T - 1, self.X.shape[1]))
            y_history = np.zeros((len(batch_idx), self.T - 1))

            for j in range(len(batch_idx)):
                if on_train:
                    X[j, :, :] = self.X[
                        range(batch_idx[j], batch_idx[j] + self.T - 1), :]
                    y_history[j, :] = self.y[
                        range(batch_idx[j], batch_idx[j] + self.T - 1)]
                else:
                    X[j, :, :] = self.X[
                        range(batch_idx[j] + self.train_timesteps - self.T,
                              batch_idx[j] + self.train_timesteps - 1), :]
                    y_history[j, :] = self.y[
                        range(batch_idx[j] + self.train_timesteps - self.T,
                              batch_idx[j] + self.train_timesteps - 1)]

            y_history = Variable(torch.from_numpy(
                y_history).type(torch.FloatTensor).to(self.device))
            X_tensor = Variable(torch.from_numpy(
                X).type(torch.FloatTensor).to(self.device))

            if return_attn:
                _, input_encoded, input_attn = self.Encoder(
                    X_tensor, return_attn=True)
                all_attn.append(input_attn.detach().cpu().numpy())
            else:
                _, input_encoded = self.Encoder(X_tensor)

            y_pred[i:(i + self.batch_size)] = self.Decoder(
                input_encoded, y_history).cpu().data.numpy()[:, 0]

            i += self.batch_size

        if return_attn:
            all_attn = np.concatenate(all_attn, axis=0)
            return y_pred, all_attn
        else:
            return y_pred
