# ngbm_ols_metrics_trend.py
# NGBM(1,1) + Fourier (OLS Method)
# Cập nhật: Thêm MAE, MSE, RMSE, Accuracy, Trend detection

import math
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ---------------------- Data load ----------------------

def load_csv(path):
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    date_col = None
    price_col = None
    for c in df.columns:
        cl = c.lower()
        if 'date' in cl or 'observation' in cl or 'time' in cl:
            date_col = c
        if 'dcoilbrent' in cl or 'brent' in cl or 'price' in cl or 'value' in cl:
            price_col = c
    if date_col is None: date_col = df.columns[0]
    if price_col is None: price_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    df = df[[date_col, price_col]].copy()
    df.columns = ['date', 'price']
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['price'] = pd.to_numeric(df['price'].replace('.', np.nan), errors='coerce')
    df = df.dropna(subset=['date']).sort_values('date').set_index('date')
    return df


# ---------------------- Metrics Calculations ----------------------

def calculate_metrics(y_true, y_pred):
    yt = np.array(y_true, dtype=float)
    yp = np.array(y_pred, dtype=float)

    # Loại bỏ các giá trị 0 trong y_true để tránh lỗi chia cho 0 khi tính MAPE
    mask = (yt != 0)
    if mask.sum() == 0:
        return {'mae': 0, 'mse': 0, 'rmse': 0, 'mape': 0, 'accuracy': 0}

    yt = yt[mask]
    yp = yp[mask]

    # 1. MAE (Mean Absolute Error)
    mae = np.mean(np.abs(yt - yp))

    # 2. MSE (Mean Squared Error)
    mse = np.mean((yt - yp) ** 2)

    # 3. RMSE (Root Mean Squared Error)
    rmse = np.sqrt(mse)

    # 4. MAPE (Mean Absolute Percentage Error)
    mape_val = np.mean(np.abs((yt - yp) / yt)) * 100.0

    # 5. Accuracy (Theo bài báo: 100% - MAPE)
    accuracy = 100.0 - mape_val

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'mape': mape_val,
        'accuracy': accuracy
    }


# ---------------------- NGBM(1,1) Core ----------------------

def compute_ago(x0):
    return np.cumsum(x0)


def background_value(x1, p=0.5):
    return p * x1[1:] + (1 - p) * x1[:-1]


def estimate_params(x0, n=0.0, p=0.5):
    m = len(x0)
    if m < 4: return 0, 0
    x1 = compute_ago(x0)
    z = background_value(x1, p=p)
    Y = x0[1:].reshape(-1, 1)
    B = np.hstack([-z.reshape(-1, 1), (z ** n).reshape(-1, 1)])
    theta, *_ = np.linalg.lstsq(B, Y, rcond=None)
    a = float(theta[0, 0])
    b = float(theta[1, 0])
    return a, b


def ngbm_predict(x0, a, b, n=0.0):
    m = len(x0)
    eps = 1e-12
    denom = 1.0 - n
    x1_hat = np.zeros(m, dtype=float)
    x0_1 = float(x0[0])

    if abs(denom) < eps:
        for k in range(1, m + 1):
            x1_hat[k - 1] = ((x0_1 - b / a) * math.exp(-a * (k - 1)) + b / a)
    else:
        const = (x0_1 ** denom - b / a) if abs(a) > eps else (x0_1 ** denom)
        for k in range(1, m + 1):
            term = const * math.exp(-a * denom * (k - 1)) + b / a if abs(a) > eps else const + b * (k - 1)
            if term <= 0: term = max(term, 1e-12)
            x1_hat[k - 1] = term ** (1.0 / denom)

    x0_hat = np.zeros(m, dtype=float)
    x0_hat[0] = x0[0]
    for k in range(1, m):
        x0_hat[k] = x1_hat[k] - x1_hat[k - 1]
    return x1_hat, x0_hat


# ---------------------- Fourier OLS (Paper Method) ----------------------

def train_fourier_ols(residuals, Z=3):
    m = len(residuals)
    T = m - 1
    if T < 1: T = 1

    k_vals = np.arange(1, m + 1)
    P_matrix = []

    for k in k_vals:
        row = [0.5]
        for i in range(1, Z + 1):
            omega = 2 * math.pi * i / T
            row.append(math.cos(omega * k))
            row.append(math.sin(omega * k))
        P_matrix.append(row)

    P = np.array(P_matrix)
    Y = residuals.reshape(-1, 1)

    C, res, rank, s = np.linalg.lstsq(P, Y, rcond=None)
    return C.flatten(), T


def predict_fourier_ols(C, Z, T, k_values):
    preds = []
    for k in k_values:
        val = 0.5 * C[0]
        for i in range(1, Z + 1):
            idx_a = 1 + (i - 1) * 2
            idx_b = 2 + (i - 1) * 2
            ai = C[idx_a]
            bi = C[idx_b]
            omega = 2 * math.pi * i / T
            val += ai * math.cos(omega * k) + bi * math.sin(omega * k)
        preds.append(val)
    return np.array(preds)


# ---------------------- Training pipeline ----------------------

def train_and_forecast(series, train_len=None, p=0.5, n_grid=None, optimize_n=True,
                       forecast_horizon=30, apply_fourier=False, fourier_Z=3):
    if train_len is None: train_len = len(series)
    if train_len < 5: raise ValueError("Window size must be >= 5")

    series_train = series.iloc[-train_len:]
    x0 = series_train.values.astype(float)
    m = len(x0)

    # 2. Tìm tham số NGBM n tối ưu
    if n_grid is None: n_grid = np.linspace(-2.0, 2.0, 41)
    if optimize_n:
        best_n = None;
        best_mape = float('inf');
        best_a = None;
        best_b = None
        for n in n_grid:
            try:
                a, b = estimate_params(x0, n=n, p=p)
                _, x0_hat = ngbm_predict(x0, a, b, n=n)
                # Dùng MAPE sơ bộ để tối ưu n
                metrics = calculate_metrics(x0, x0_hat)
                s = metrics['mape']
                if s < best_mape:
                    best_mape = s;
                    best_n = n;
                    best_a = a;
                    best_b = b
            except Exception:
                continue
        if best_n is None: best_n = 0.0; best_a, best_b = estimate_params(x0, n=0.0, p=p)
        n_opt, a_opt, b_opt = best_n, best_a, best_b
    else:
        n_opt = n_grid[0] if len(n_grid) > 0 else 0.0
        a_opt, b_opt = estimate_params(x0, n=n_opt, p=p)

    # 3. Tính toán đường NGBM gốc (Fitting)
    x1_hat, x0_hat = ngbm_predict(x0, a_opt, b_opt, n=n_opt)
    residuals = x0 - x0_hat

    # 4. Xử lý Fourier (OLS Method)
    x0_hat_corrected = x0_hat.copy()
    fourier_coeffs = None
    period_T = m - 1

    max_Z_theoretical = int((m - 1) / 2) - 1
    if max_Z_theoretical < 1: max_Z_theoretical = 1

    current_Z = int(fourier_Z)
    if current_Z > max_Z_theoretical:
        current_Z = max_Z_theoretical
    if current_Z < 1: current_Z = 1

    if apply_fourier:
        fourier_coeffs, period_T = train_fourier_ols(residuals, Z=current_Z)
        k_past = np.arange(1, m + 1)
        residuals_fitted = predict_fourier_ols(fourier_coeffs, current_Z, period_T, k_past)
        x0_hat_corrected = x0_hat + residuals_fitted

    # Tính toán bộ chỉ số cuối cùng (Fitting Metrics)
    final_metrics = calculate_metrics(x0, x0_hat_corrected)

    # 5. DỰ BÁO TƯƠNG LAI
    H = forecast_horizon
    total_len = m + H

    # A. Dự báo Trend NGBM
    x1_fore = np.zeros(total_len, dtype=float)
    denom = 1.0 - n_opt
    eps = 1e-12

    if abs(denom) < eps:
        for k in range(1, total_len + 1):
            if k <= m:
                x1_fore[k - 1] = x1_hat[k - 1]
            else:
                x1_fore[k - 1] = x1_fore[k - 2] + x0_hat_corrected[-1]
    else:
        const = (x0[0] ** denom - b_opt / a_opt) if abs(a_opt) > eps else (x0[0] ** denom)
        for k in range(1, total_len + 1):
            term = const * math.exp(-a_opt * denom * (k - 1)) + b_opt / a_opt if abs(a_opt) > eps else const + b_opt * (
                        k - 1)
            if term <= 0: term = max(term, 1e-12)
            x1_fore[k - 1] = term ** (1.0 / denom)

    x0_fore = np.zeros(total_len, dtype=float)
    x0_fore[0] = x0[0]
    for k in range(1, total_len):
        x0_fore[k] = x1_fore[k] - x1_fore[k - 1]

    # B. Dự báo Fourier OLS (Extrapolation)
    x0_fore_final = x0_fore.copy()

    if apply_fourier and fourier_coeffs is not None:
        k_future = np.arange(m + 1, m + H + 1)
        residuals_forecast = predict_fourier_ols(fourier_coeffs, current_Z, period_T, k_future)
        x0_fore_final[:m] = x0_hat_corrected
        x0_fore_final[m:] += residuals_forecast

    # 6. Xác định xu hướng (Trend Direction)
    # So sánh giá cuối cùng của quá khứ với giá cuối cùng của dự báo
    last_actual = x0[-1]
    last_forecast = x0_fore_final[-1]
    trend_val = last_forecast - last_actual
    trend_str = "TĂNG ↗" if trend_val > 0 else "GIẢM ↘"

    # 7. Kết quả
    last_date = series_train.index[-1]
    future_index = pd.bdate_range(start=last_date, periods=H + 1, freq='B')[1:]
    full_index = np.concatenate([series_train.index.values, future_index.values])
    fitted_series = pd.Series(index=series_train.index, data=x0_fore_final[:m])
    forecast_series = pd.Series(index=full_index, data=x0_fore_final)

    return {
        'n_opt': n_opt, 'a': a_opt, 'b': b_opt,
        'metrics': final_metrics,  # Chứa MAE, MSE, RMSE, MAPE, Accuracy
        'trend': trend_str,
        'fitted_series': fitted_series,
        'forecast_series': forecast_series,
        'train_series': series_train,
        'params': {'window': train_len, 'fourier_Z': current_Z if apply_fourier else 0}
    }


# ---------------------- GUI ----------------------

class NGBMApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NGBM(1,1) Pro - Evaluation Metrics Included")
        self.geometry("1100x750")
        self._build_widgets()
        self.current_results = None

    def _build_widgets(self):
        frm_left = tk.Frame(self, padx=8, pady=8)
        frm_left.pack(side=tk.LEFT, fill=tk.Y)
        frm_right = tk.Frame(self, padx=8, pady=8)
        frm_right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        row = 0
        tk.Label(frm_left, text="CSV file:").grid(row=row, column=0, sticky='w')
        self.entry_path = tk.Entry(frm_left, width=40)
        self.entry_path.grid(row=row, column=1, pady=2)
        tk.Button(frm_left, text="Browse", command=self.browse_file).grid(row=row, column=2, padx=4)
        row += 1

        tk.Label(frm_left, text="--- Model Settings ---", font=("Arial", 10, "bold")).grid(row=row, column=0,
                                                                                           columnspan=2, pady=5)
        row += 1

        # WINDOW SIZE
        tk.Label(frm_left, text="Window Size (Points):", fg="blue").grid(row=row, column=0, sticky='w')
        self.spin_window = tk.Spinbox(frm_left, from_=20, to=500, increment=10, width=10)
        self.spin_window.delete(0, tk.END);
        self.spin_window.insert(0, "80")
        self.spin_window.grid(row=row, column=1, sticky='w')
        row += 1

        # FOURIER SETTINGS
        self.var_fourier = tk.IntVar(value=1)
        tk.Checkbutton(frm_left, text="Apply Fourier", variable=self.var_fourier, font=("Arial", 9, "bold")).grid(
            row=row, column=0, sticky='w')

        self.var_auto_z = tk.IntVar(value=1)
        tk.Checkbutton(frm_left, text="Auto-find Best Z", variable=self.var_auto_z, fg="red").grid(row=row, column=1,
                                                                                                   sticky='w')
        row += 1

        tk.Label(frm_left, text="Manual Z (if not Auto):").grid(row=row, column=0, sticky='w')
        self.spin_fourier_z = tk.Spinbox(frm_left, from_=1, to=50, width=6);
        self.spin_fourier_z.delete(0, tk.END);
        self.spin_fourier_z.insert(0, "5")
        self.spin_fourier_z.grid(row=row, column=1, sticky='w')
        row += 1

        # N OPTIMIZATION
        self.var_opt_n = tk.IntVar(value=1)
        tk.Checkbutton(frm_left, text="Optimize 'n'", variable=self.var_opt_n).grid(row=row, column=0, columnspan=2,
                                                                                    sticky='w')
        row += 1

        tk.Label(frm_left, text="n grid (search range):").grid(row=row, column=0, sticky='w')
        self.entry_n_grid = tk.Entry(frm_left, width=18);
        self.entry_n_grid.insert(0, "-2,2,41")
        self.entry_n_grid.grid(row=row, column=1, sticky='w')
        row += 1

        # OTHER PARAMS
        tk.Label(frm_left, text="Forecast horizon (days):").grid(row=row, column=0, sticky='w')
        self.spin_horizon = tk.Spinbox(frm_left, from_=1, to=365, increment=1, width=10)
        self.spin_horizon.delete(0, tk.END);
        self.spin_horizon.insert(0, "30")
        self.spin_horizon.grid(row=row, column=1, sticky='w')
        row += 1

        tk.Label(frm_left, text="p (coeff):").grid(row=row, column=0, sticky='w')
        self.entry_p = tk.Entry(frm_left, width=8);
        self.entry_p.insert(0, "0.5")
        self.entry_p.grid(row=row, column=1, sticky='w')
        row += 1

        tk.Button(frm_left, text="RUN MODEL", command=self.run_ngbm, bg="#4CAF50", fg="white",
                  font=("Arial", 10, "bold"), height=2, width=15).grid(row=row, column=0, columnspan=3, pady=15)
        row += 1

        tk.Button(frm_left, text="Save plot (PNG)", command=self.save_plot).grid(row=row, column=1, pady=4)
        row += 1
        tk.Button(frm_left, text="Save forecast CSV", command=self.save_forecast_csv).grid(row=row, column=1, pady=4)
        row += 1

        tk.Label(frm_left, text="Status:").grid(row=row, column=0, sticky='w')
        self.lbl_status = tk.Label(frm_left, text="Idle", fg="blue");
        self.lbl_status.grid(row=row, column=1, sticky='w')
        row += 1

        tk.Label(frm_left, text="Evaluation Metrics:", font=("Arial", 10, "bold")).grid(row=row, column=0, sticky='w',
                                                                                        pady=(10, 0))
        row += 1

        # Textbox hiển thị thông tin
        self.txt_info = tk.Text(frm_left, height=14, width=45)
        self.txt_info.grid(row=row, column=0, columnspan=3)
        row += 1

        self.fig, self.ax = plt.subplots(figsize=(7, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=frm_right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def browse_file(self):
        f = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if f:
            self.entry_path.delete(0, tk.END);
            self.entry_path.insert(0, f)

    def run_ngbm(self):
        path = self.entry_path.get().strip()
        if not path:
            messagebox.showerror("Error", "Please select CSV file.")
            return

        try:
            self.lbl_status.config(text="Processing...", fg="orange");
            self.update_idletasks()
            df = load_csv(path)
            series_full = df['price'].dropna()

            try:
                window_size = int(self.spin_window.get())
            except:
                raise ValueError("Window size invalid")

            if window_size > len(series_full):
                raise ValueError(f"Window ({window_size}) lớn hơn tổng dữ liệu ({len(series_full)})")

            horizon = int(self.spin_horizon.get())
            p = float(self.entry_p.get())
            opt_n = bool(self.var_opt_n.get())
            apply_fourier = bool(self.var_fourier.get())

            s = self.entry_n_grid.get().strip()
            start, stop, steps = [float(x.strip()) for x in s.split(',')]
            n_grid = np.linspace(start, stop, int(steps))

            # Auto Z Logic
            final_Z = 3
            if apply_fourier:
                if self.var_auto_z.get():
                    self.lbl_status.config(text="Scanning best Z...", fg="red");
                    self.update_idletasks()
                    max_limit_Z = int((window_size - 1) / 2) - 1
                    if max_limit_Z < 1: max_limit_Z = 1
                    search_range = min(max_limit_Z, 20)

                    best_mape = float('inf')
                    best_z_found = 1

                    for z_candidate in range(1, search_range + 1):
                        try:
                            res_test = train_and_forecast(
                                series_full, train_len=window_size, p=p, n_grid=n_grid,
                                optimize_n=opt_n, forecast_horizon=horizon,
                                apply_fourier=True, fourier_Z=z_candidate
                            )
                            if res_test['metrics']['mape'] < best_mape:
                                best_mape = res_test['metrics']['mape']
                                best_z_found = z_candidate
                        except:
                            continue
                    final_Z = best_z_found
                    self.spin_fourier_z.delete(0, tk.END);
                    self.spin_fourier_z.insert(0, str(final_Z))
                else:
                    final_Z = int(self.spin_fourier_z.get())

            # Run Model
            self.lbl_status.config(text="Finalizing...", fg="orange");
            self.update_idletasks()
            results = train_and_forecast(
                series_full, train_len=window_size, p=p, n_grid=n_grid,
                optimize_n=opt_n, forecast_horizon=horizon,
                apply_fourier=apply_fourier, fourier_Z=final_Z
            )

            self.current_results = results
            self._update_plot(results)
            self._update_info(results)
            self.lbl_status.config(text="Done", fg="green")

        except Exception as e:
            self.lbl_status.config(text="Error", fg="red")
            messagebox.showerror("Error", str(e))

    def _update_plot(self, results):
        self.ax.clear()
        train = results['train_series']
        fitted = results['fitted_series']
        forecast = results['forecast_series']

        self.ax.plot(train.index, train.values, label='Actual', alpha=0.6, color='black')
        self.ax.plot(fitted.index, fitted.values, label='Fitted', linestyle='--', color='blue')

        future_idx = forecast.index[forecast.index > train.index[-1]]
        self.ax.plot(future_idx, forecast.loc[future_idx].values, label='Forecast', marker='o', markersize=3,
                     color='red')

        info_title = f"MAPE={results['metrics']['mape']:.2f}% | Win={len(train)} | Z={results['params']['fourier_Z']}"
        self.ax.set_title(info_title)
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        self.fig.autofmt_xdate()
        self.canvas.draw()

    def _update_info(self, results):
        self.txt_info.delete('1.0', tk.END)
        metrics = results['metrics']

        self.txt_info.insert(tk.END, f"=== KẾT QUẢ DỰ BÁO ===\n")
        self.txt_info.insert(tk.END, f"Xu hướng: {results['trend']}\n")
        self.txt_info.insert(tk.END, f"----------------------\n")
        self.txt_info.insert(tk.END, f"MAE      : {metrics['mae']:.4f}\n")
        self.txt_info.insert(tk.END, f"MSE      : {metrics['mse']:.4f}\n")
        self.txt_info.insert(tk.END, f"RMSE     : {metrics['rmse']:.4f}\n")
        self.txt_info.insert(tk.END, f"MAPE     : {metrics['mape']:.2f} %\n")
        self.txt_info.insert(tk.END, f"Accuracy : {metrics['accuracy']:.2f} %\n")
        self.txt_info.insert(tk.END, f"----------------------\n")
        self.txt_info.insert(tk.END, f"Window   : {results['params']['window']}\n")
        self.txt_info.insert(tk.END, f"Fourier Z: {results['params']['fourier_Z']}\n")
        self.txt_info.insert(tk.END, f"NGBM n   : {results['n_opt']:.4f}\n")

    def save_plot(self):
        if self.current_results is None: return
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG file", "*.png")])
        if p: self.fig.savefig(p); messagebox.showinfo("Saved", f"Saved to {p}")

    def save_forecast_csv(self):
        if self.current_results is None: return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV file", "*.csv")])
        if p:
            fc = self.current_results['forecast_series']
            pd.DataFrame({'date': fc.index, 'forecast': fc.values}).to_csv(p, index=False)
            messagebox.showinfo("Saved", f"Saved to {p}")


def main():
    app = NGBMApp()
    app.mainloop()


if __name__ == "__main__":
    main()