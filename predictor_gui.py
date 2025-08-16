import tkinter as tk
from tkinter import ttk, messagebox
import threading
from datetime import datetime

from predictor import StockPredictor, PredictionResult
from data_manager import DataManager

class PredictorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Quant Stock Predictor")
        self.geometry("720x520")
        self.resizable(False, False)

        self.dm = DataManager()
        self.predictor = StockPredictor(self.dm)
        self.last_result: PredictionResult | None = None

        self._build_ui()
        self._load_cached_symbols()

    def _build_ui(self):
        top = ttk.LabelFrame(self, text="Inputs")
        top.pack(fill="x", padx=10, pady=10)

        # Ticker
        ttk.Label(top, text="Ticker:").grid(row=0, column=0, padx=5, pady=8, sticky="e")
        self.symbol_var = tk.StringVar()
        self.symbol_combo = ttk.Combobox(top, textvariable=self.symbol_var, width=20, state="readonly")
        self.symbol_combo.grid(row=0, column=1, padx=5, pady=8)

        self.refresh_btn = ttk.Button(top, text="Refresh", command=self._load_cached_symbols)
        self.refresh_btn.grid(row=0, column=2, padx=5, pady=8)

        # Horizon (months)
        ttk.Label(top, text="Horizon (months):").grid(row=0, column=3, padx=5, pady=8, sticky="e")
        self.months_var = tk.IntVar(value=1)
        self.months_spin = ttk.Spinbox(top, from_=1, to=24, textvariable=self.months_var, width=6)
        self.months_spin.grid(row=0, column=4, padx=5, pady=8)

        # As-of selection
        asof_frame = ttk.Frame(top)
        asof_frame.grid(row=1, column=0, columnspan=5, sticky="w", padx=5, pady=6)
        ttk.Label(asof_frame, text="As of:").pack(side="left")
        self.asof_mode = tk.StringVar(value="latest")
        ttk.Radiobutton(asof_frame, text="Latest", value="latest", variable=self.asof_mode,
                        command=self._toggle_date_entry).pack(side="left", padx=(8, 0))
        ttk.Radiobutton(asof_frame, text="Custom date", value="custom", variable=self.asof_mode,
                        command=self._toggle_date_entry).pack(side="left", padx=(8, 6))
        ttk.Label(asof_frame, text="YYYY-MM-DD:").pack(side="left")
        self.asof_entry = ttk.Entry(asof_frame, width=14)
        self.asof_entry.pack(side="left")
        self.asof_entry.configure(state="disabled")

        # Buttons
        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=10)
        self.run_btn = ttk.Button(btns, text="Run Prediction", command=self._on_run)
        self.run_btn.pack(side="left", padx=5, pady=5)

        self.show_feats_btn = ttk.Button(btns, text="Show Feature Snapshot", command=self._show_features, state="disabled")
        self.show_feats_btn.pack(side="left", padx=5, pady=5)

        # Status
        status_frame = ttk.Frame(self)
        status_frame.pack(fill="x", padx=10)
        ttk.Label(status_frame, text="Status:").pack(side="left")
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(status_frame, textvariable=self.status_var).pack(side="left", padx=6)

        # Output
        out = ttk.LabelFrame(self, text="Prediction")
        out.pack(fill="both", expand=True, padx=10, pady=10)
        self.text = tk.Text(out, height=20, wrap="word")
        self.text.pack(fill="both", expand=True, padx=6, pady=6)
        self.text.configure(state="disabled")

        for i in range(5):
            top.grid_columnconfigure(i, weight=0)

    def _toggle_date_entry(self):
        if self.asof_mode.get() == "custom":
            self.asof_entry.configure(state="normal")
        else:
            self.asof_entry.configure(state="disabled")

    def _load_cached_symbols(self):
        try:
            symbols = self.dm.get_available_symbols()
            self.symbol_combo["values"] = symbols
            if symbols and not self.symbol_var.get():
                self.symbol_var.set(symbols[0])
        except Exception as e:
            messagebox.showwarning("Cache", f"Could not load cached symbols: {e}")

    def _append_text(self, msg: str):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("end", msg)
        self.text.configure(state="disabled")
        self.text.see("end")

    def _fmt_money(self, x: float) -> str:
        return f"${x:,.2f}"

    def _fmt_pct(self, x: float) -> str:
        return f"{x*100:.2f}%"

    def _on_run(self):
        symbol = (self.symbol_var.get() or '').strip().upper()
        if not symbol:
            messagebox.showinfo("Input", "Please select a ticker from the cache.")
            return
        months = max(1, int(self.months_var.get() or 1))
        as_of = None
        if self.asof_mode.get() == "custom":
            val = self.asof_entry.get().strip()
            if not val:
                messagebox.showinfo("Input", "Please enter a date in YYYY-MM-DD format.")
                return
            try:
                datetime.strptime(val, "%Y-%m-%d")
                as_of = val
            except ValueError:
                messagebox.showerror("Date", "Invalid date format. Use YYYY-MM-DD.")
                return

        self.run_btn.configure(state="disabled")
        self.show_feats_btn.configure(state="disabled")
        self.status_var.set("Running prediction...")

        def work():
            try:
                result: PredictionResult = self.predictor.predict(symbol=symbol, months=months, as_of_date=as_of)
                self.last_result = result
                # Build report
                lines = []
                lines.append(f"Symbol: {result.symbol}")
                lines.append(f"As of: {result.as_of_date.date()}  Horizon: {result.horizon_days} trading days (~{months} mo)")
                lines.append("")
                lines.append(f"Current Price:  {self._fmt_money(result.current_price)}")
                lines.append(f"Predicted Price: {self._fmt_money(result.predicted_price)}  ({self._fmt_pct(result.predicted_return)})")
                lines.append(f"Low Band:       {self._fmt_money(result.lower_price)}  ({self._fmt_pct(result.lower_return)})")
                lines.append(f"High Band:      {self._fmt_money(result.upper_price)}  ({self._fmt_pct(result.upper_return)})")
                lines.append("")
                direction = "Up" if result.predicted_return >= 0 else "Down"
                prob_up = float(result.prob_up)
                prob_down = 1.0 - prob_up
                dir_prob = float(result.confidence)  # already aligned to predicted direction
                lines.append(f"Predicted Direction: {direction}")
                lines.append(f"Direction Probability: {self._fmt_pct(dir_prob)}")
                lines.append(f"Prob Up: {self._fmt_pct(prob_up)}   Prob Down: {self._fmt_pct(prob_down)}")
                lines.append("")
                lines.append("Note: Bands are model quantile estimates; direction probability reflects model's confidence in the predicted direction.")

                self.after(0, lambda: self._append_text("\n".join(lines)))
                self.after(0, lambda: self.status_var.set("Prediction complete."))
                self.after(0, lambda: self.show_feats_btn.configure(state="normal"))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Prediction", str(e)))
                self.after(0, lambda: self.status_var.set("Prediction failed."))
            finally:
                self.after(0, lambda: self.run_btn.configure(state="normal"))

        threading.Thread(target=work, daemon=True).start()

    def _show_features(self):
        if not self.last_result:
            messagebox.showinfo("Features", "Run a prediction first.")
            return
        top = tk.Toplevel(self)
        top.title("Feature Snapshot")
        top.geometry("520x480")
        txt = tk.Text(top, wrap="word")
        txt.pack(fill="both", expand=True)
        feats = self.last_result.features_used
        items = sorted(feats.items(), key=lambda kv: kv[0].lower())
        lines = [f"{k}: {v:.6f}" for k, v in items]
        txt.insert("end", "\n".join(lines))
        txt.configure(state="disabled")

if __name__ == "__main__":
    app = PredictorApp()
    app.mainloop()
