import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations_with_replacement
from scipy.linalg import cholesky
from typing import List, Dict, Tuple

class MPSA:
    def __init__(self, df: pd.DataFrame, input_cols: List[str], output_cols: List[str]):
        self.df = df.dropna().copy()
        self.X_cols = input_cols
        self.Y_cols = output_cols
        self.n = len(self.X_cols)
        self.m = len(self.Y_cols)
        assert self.n >= self.m, "The implementation expects n >= m for this analysis."

        # Interval centers and radii are computed from the data.
        xmin = self.df[self.X_cols].min().values
        xmax = self.df[self.X_cols].max().values
        self.x_c = (xmax + xmin) / 2.0
        self.x_r = (xmax - xmin) / 2.0
        eps = 1e-12
        self.x_r[self.x_r < eps] = eps


        if 'ad' in self.X_cols:
            i_ad = self.X_cols.index('ad')
            self.x_r[i_ad] = max(0.2, eps)

        if 'rjy' in self.X_cols:
            i_rjy = self.X_cols.index('rjy')
            self.x_r[i_rjy] = max(0.35, eps)

        if 'sw' in self.X_cols:
            i_sw = self.X_cols.index('sw')
            self.x_r[i_sw] = max(0.95, eps)

        if 'yszd' in self.X_cols:
            i_yszd = self.X_cols.index('yszd')
            self.x_r[i_yszd] = max(0.75, eps)

        if 'pH' in self.X_cols:
            i_pH = self.X_cols.index('pH')
            self.x_r[i_pH] = max(0.3, eps)

        if 'jcsl' in self.X_cols:
            i_jcsl = self.X_cols.index('jcsl')
            self.x_r[i_jcsl] = max(0.25, eps)

        if 'zl' in self.X_cols:
            i_zl = self.X_cols.index('zl')
            self.x_r[i_zl] = max(0.6, eps)

        # Non-probabilistic correlation matrix based on Spearman correlation.
        rho_x = self.df[self.X_cols].corr(method='spearman').values
        rho_x = self._make_spd(rho_x)
        self.H = cholesky(rho_x, lower=True)
        w = 1.0 / np.sum(np.abs(self.H), axis=1)
        self.w = w
        self.T = np.diag(w)
        self.C = self.T @ self.H
        self.R = np.diag(self.x_r)
        self.S = self.R @ self.C @ self.C.T @ self.R

        Z = self.df[self.X_cols].values - self.x_c
        Phi, col_slices = self._build_quad_design(Z)
        self.alpha = {}
        self.beta = {}
        for y in self.Y_cols:
            yv = self.df[y].values
            coef, *_ = np.linalg.lstsq(Phi, yv, rcond=None)
            a, b_vec, C_upper = self._unpack_coefs(coef, col_slices)
            self.alpha[y] = b_vec
            beta = np.zeros((self.n, self.n))
            for i in range(self.n):
                for j in range(i, self.n):
                    c_ij = C_upper[i, j]
                    if i == j:
                        beta[i, i] = 2.0 * c_ij
                    else:
                        beta[i, j] = c_ij
                        beta[j, i] = c_ij
            self.beta[y] = beta

        self.Dx = self.x_r ** 2
        self.Covx = np.outer(self.x_r, self.x_r) * rho_x
        self.W = np.diag(self.w)
        self.M = self.W @ self.Covx @ self.W

    @staticmethod
    def _make_spd(A: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
        A = (A + A.T) / 2.0
        eigvals = np.linalg.eigvalsh(A)
        if np.min(eigvals) < jitter:
            A = A + np.eye(A.shape[0]) * (jitter - np.min(eigvals) + 1e-12)
        return A

    def _build_quad_design(self, Z: np.ndarray) -> Tuple[np.ndarray, Dict[str, slice]]:
        n_samples, n = Z.shape
        cols = [np.ones(n_samples)]
        sl = {}
        sl['lin'] = slice(1, 1 + n)
        cols.extend([Z[:, i] for i in range(n)])
        quad_terms = []
        pairs = list(combinations_with_replacement(range(n), 2))
        start = 1 + n
        for (i, j) in pairs:
            quad_terms.append(Z[:, i] * Z[:, j])
        cols.extend(quad_terms)
        sl['quad'] = slice(start, start + len(pairs))
        Phi = np.column_stack(cols)
        sl['const'] = slice(0, 1)
        sl['pairs'] = pairs
        return Phi, sl

    def _unpack_coefs(self, coef: np.ndarray, sl: Dict) -> Tuple[float, np.ndarray, np.ndarray]:
        a = float(coef[sl['const']][0])
        b = coef[sl['lin']]
        pairs = sl['pairs']
        n = len(b)
        C_upper = np.zeros((n, n))
        q = 0
        for (i, j) in pairs:
            C_upper[i, j] = coef[sl['quad']][q]
            q += 1
        return a, b, C_upper

    def _dy_bracket(self, alpha: np.ndarray, beta: np.ndarray) -> float:
        term1 = float(alpha.T @ self.S @ alpha)
        term2 = 0.25 * float(np.trace(beta @ self.S @ beta.T @ self.S))
        return term1 + term2

    def _vin_vcor_per_output(self, alpha: np.ndarray, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        n = self.n
        w = self.w
        Dx = self.Dx
        Cov = self.Covx
        M = self.M
        beta_sq = beta ** 2
        sum_j_part = beta_sq @ ((w**2) * Dx)
        Vin = (w**2) * Dx * ((alpha**2) + 0.25 * sum_j_part)
        t1_vec = w * alpha
        cross1_full = t1_vec * (Cov @ (w * alpha))
        cross1_self = (w**2) * (alpha**2) * Dx
        term1 = cross1_full - cross1_self
        term2_list = []
        for i in range(n):
            bi = beta[i, :]
            val_full = bi @ M @ bi
            diag_sub = np.sum((bi**2) * ((w**2) * Dx))
            term2_i = 0.25 * (w[i]**2) * Dx[i] * (val_full - diag_sub)
            term2_list.append(term2_i)
        term2 = np.array(term2_list)
        G = beta @ M
        term3_list = []
        for i in range(n):
            s = 0.0
            for j in range(n):
                if j == i:
                    continue
                s += (w[i] * w[j] * Cov[i, j]) * (G[i, :] @ beta[j, :].T)
            term3_list.append(0.25 * s)
        term3 = np.array(term3_list)
        Vcor = term1 + term2 + term3
        By = self._dy_bracket(alpha, beta)
        return Vin, Vcor, By

    def _rho_y(self) -> Tuple[np.ndarray, np.ndarray]:
        m = self.m
        num = np.zeros((m, m))
        B = np.zeros(m)
        for r, yr in enumerate(self.Y_cols):
            ar, br = self.alpha[yr], self.beta[yr]
            B[r] = self._dy_bracket(ar, br)
        for r, yr in enumerate(self.Y_cols):
            ar, br = self.alpha[yr], self.beta[yr]
            for t, yt in enumerate(self.Y_cols):
                at, bt = self.alpha[yt], self.beta[yt]
                nrt = float(ar.T @ self.S @ at) + 0.25 * float(np.trace(br @ self.S @ bt.T @ self.S))
                num[r, t] = nrt / np.sqrt(B[r] * B[t] + 1e-30)
        rho = (num + num.T) / 2.0
        rho = self._make_spd(rho, jitter=1e-8)
        return rho, B

    def mimo_indices(self) -> pd.DataFrame:
        rho_y, B = self._rho_y()
        Dy_hat = np.ones(self.m)
        Vin_hat = np.zeros((self.n, self.m))
        Vcor_hat = np.zeros((self.n, self.m))
        for r, yr in enumerate(self.Y_cols):
            alpha = self.alpha[yr]
            beta  = self.beta[yr]
            Vin, Vcor, By = self._vin_vcor_per_output(alpha, beta)
            Vin_hat[:, r] = Vin / By
            Vcor_hat[:, r] = Vcor / By
        denom = float(np.sqrt(Dy_hat.T @ rho_y @ Dy_hat) + 1e-30)
        S_in = []
        S_cor = []
        for i in range(self.n):
            num_in = float(Vin_hat[i, :].T @ rho_y @ Dy_hat)
            num_cor = float(Vcor_hat[i, :].T @ rho_y @ Dy_hat)
            S_in.append(num_in / denom)
            S_cor.append(num_cor / denom)
        df = pd.DataFrame({
            'input': self.X_cols,
            'S_in': S_in,
            'S_cor': S_cor,
            'S_total': np.array(S_in) + np.array(S_cor)
        }).sort_values('S_total', ascending=False).reset_index(drop=True)
        return df


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    file_path = root / "data.csv"
    df = pd.read_csv(file_path)

    input_cols  = ['hyl','pH','ad','rjy','sw','ddl','yszd','zl','jcsl']
    output_cols = ['cszd','czzd','jfl']

    mpsa = MPSA(df, input_cols, output_cols)
    mimo = mpsa.mimo_indices()

    save_path = root / "computed.csv"
    mimo.to_csv(save_path, index=False)
    print(f"MIMO results were saved to: {save_path}")
