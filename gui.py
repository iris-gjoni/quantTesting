import tkinter as tk
from tkinter import ttk, messagebox
import threading

from analyzer import StockAnalyzer
from data_manager import DataManager
from visualizer import Visualizer

class StockAnalysisApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Quant Stock Analyzer")
        self.geometry("780x520")
        self.resizable(False, False)

        self.data_manager = DataManager()
        self.analyzer = StockAnalyzer()
        self.visualizer = Visualizer()
        self.last_df = None
        self.last_ticker = None

        self._build_ui()
        self._load_cached_symbols()

    def _build_ui(self):
        # Top frame for inputs
        top = ttk.LabelFrame(self, text="Inputs")
        top.pack(fill="x", padx=10, pady=10)

        # Ticker input
        ttk.Label(top, text="Ticker:").grid(row=0, column=0, padx=5, pady=8, sticky="w")
        self.ticker_var = tk.StringVar()
        self.ticker_entry = ttk.Entry(top, textvariable=self.ticker_var, width=20)
        self.ticker_entry.grid(row=0, column=1, padx=5, pady=8)

        # Cached symbols dropdown
        ttk.Label(top, text="Cached:").grid(row=0, column=2, padx=5, pady=8, sticky="e")
        self.cached_var = tk.StringVar()
        self.cached_combo = ttk.Combobox(top, textvariable=self.cached_var, width=20, state="readonly")
        self.cached_combo.grid(row=0, column=3, padx=5, pady=8)
        self.cached_combo.bind("<<ComboboxSelected>>", self._on_cached_selected)

        # Period selection
        ttk.Label(top, text="Period:").grid(row=0, column=4, padx=5, pady=8, sticky="e")
        self.period_var = tk.StringVar(value="5y")
        self.period_combo = ttk.Combobox(top, textvariable=self.period_var, state="readonly",
                                         values=["1y", "2y", "5y", "10y", "max"], width=8)
        self.period_combo.grid(row=0, column=5, padx=5, pady=8)

        # Force refresh
        self.force_refresh_var = tk.BooleanVar(value=False)
        self.force_check = ttk.Checkbutton(top, text="Force refresh", variable=self.force_refresh_var)
        self.force_check.grid(row=0, column=6, padx=10, pady=8)

        # Show popup charts
        self.show_popups_var = tk.BooleanVar(value=True)
        self.show_popups_check = ttk.Checkbutton(top, text="Show popup charts", variable=self.show_popups_var)
        self.show_popups_check.grid(row=0, column=7, padx=10, pady=8)

        # Action buttons
        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=10)

        self.run_btn = ttk.Button(btns, text="Run Analysis", command=self._on_run)
        self.run_btn.pack(side="left", padx=5, pady=5)

        self.show_interactive_btn = ttk.Button(btns, text="Show Interactive Chart", command=self._on_show_interactive, state="disabled")
        self.show_interactive_btn.pack(side="left", padx=5, pady=5)

        self.refresh_cache_btn = ttk.Button(btns, text="Refresh Cached List", command=self._load_cached_symbols)
        self.refresh_cache_btn.pack(side="left", padx=5, pady=5)

        # Status
        status_frame = ttk.Frame(self)
        status_frame.pack(fill="x", padx=10)
        ttk.Label(status_frame, text="Status:").pack(side="left")
        self.status_var = tk.StringVar(value="Ready.")
        self.status_label = ttk.Label(status_frame, textvariable=self.status_var)
        self.status_label.pack(side="left", padx=6)

        # Results
        res = ttk.LabelFrame(self, text="Summary")
        res.pack(fill="both", expand=True, padx=10, pady=10)
        self.text = tk.Text(res, height=18, wrap="word")
        self.text.pack(fill="both", expand=True, padx=6, pady=6)
        self.text.configure(state="disabled")

        # Footer
        footer = ttk.Frame(self)
        footer.pack(fill="x", padx=10, pady=(0,10))
        ttk.Label(footer, text="Charts will open in separate windows.").pack(side="left")

        for i in range(8):
            top.grid_columnconfigure(i, weight=0)

    def _show_charts(self, charts):
        """Display matplotlib figures on the main thread, non-blocking."""
        try:
            for fig in charts:
                try:
                    fig.show()  # non-blocking because plt.ion() is enabled in Visualizer
                except Exception:
                    pass
        except Exception:
            pass

    def _set_status(self, msg: str):
        self.status_var.set(msg)
        self.update_idletasks()

    def _append_text(self, msg: str):
        self.text.configure(state="normal")
        self.text.insert("end", msg + "\n")
        self.text.configure(state="disabled")
        self.text.see("end")

    def _load_cached_symbols(self):
        try:
            symbols = self.data_manager.get_available_symbols()
            self.cached_combo["values"] = symbols
        except Exception as e:
            messagebox.showwarning("Cache", f"Could not load cached symbols: {e}")

    def _on_cached_selected(self, _e):
        val = self.cached_var.get()
        if val:
            self.ticker_var.set(val)

    def _on_run(self):
        ticker = self.ticker_var.get().strip().upper()
        if not ticker:
            messagebox.showinfo("Input", "Please enter a ticker symbol.")
            return

        period = self.period_var.get()
        force = self.force_refresh_var.get()
        show_popups = self.show_popups_var.get()

        self.run_btn.configure(state="disabled")
        self._set_status("Fetching data...")
        self._append_text(f"Starting analysis for {ticker} (period={period}, force_refresh={force}, show_popups={show_popups})")

        def work():
            try:
                df = self.data_manager.fetch_stock_data(ticker, period=period, force_refresh=force)
                if df is None or df.empty:
                    raise RuntimeError("No data returned.")

                analyzed_df, stats = self.analyzer.perform_full_analysis(df)
                trends = self.analyzer.analyze_trend(analyzed_df)

                # Create charts (do NOT show in worker thread)
                charts = self.visualizer.show_all_charts(analyzed_df, stats, ticker)

                # Prepare summary
                summary = []
                summary.append(f"Ticker: {ticker}")
                summary.append(f"Rows: {len(analyzed_df)}  Range: {analyzed_df.index.min().date()} -> {analyzed_df.index.max().date()}")
                summary.append("")
                summary.append("Trends:")
                for k, v in trends.items():
                    summary.append(f"  - {k.replace('_',' ').title()}: {v}")
                summary.append("")
                summary.append("Key Stats:")
                summary.append(f"  Annualized Return: {stats.get('annualized_return',0)*100:.2f}%")
                summary.append(f"  Annualized Volatility: {stats.get('annualized_volatility',0)*100:.2f}%")
                summary.append(f"  Sharpe: {stats.get('sharpe_ratio',0):.2f}  Sortino: {stats.get('sortino_ratio',0):.2f}")
                summary.append(f"  Max Drawdown: {stats.get('max_drawdown',0)*100:.2f}%")
                summary.append(f"  Price vs 50DMA: {stats.get('current_vs_50dma',0):.2f}%")
                summary.append(f"  Price vs 200DMA: {stats.get('current_vs_200dma',0):.2f}%")
                summary.append(f"  Price vs 4YMA: {stats.get('current_vs_4yma',0):.2f}%")

                status_msg = "Analysis complete. " + ("Charts opened. " if show_popups else "No charts opened. ") + "Use 'Show Interactive Chart' any time."

                # Update UI on main thread
                self.after(0, lambda: self._append_text("\n".join(summary)))
                self.after(0, lambda: self._set_status(status_msg))
                self.after(0, lambda: self.show_interactive_btn.configure(state="normal"))
                if show_popups:
                    self.after(0, lambda: self._show_charts(charts))

                # Store last analyzed df for interactive chart
                self.last_df = analyzed_df
                self.last_ticker = ticker

            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.after(0, lambda: self._set_status("Error during analysis."))
            finally:
                self.after(0, lambda: self.run_btn.configure(state="normal"))

        threading.Thread(target=work, daemon=True).start()

    def _on_show_interactive(self):
        if not hasattr(self, 'last_df') or self.last_df is None:
            messagebox.showinfo("Interactive", "Run an analysis first.")
            return
        fig = self.visualizer.create_interactive_chart(self.last_df, self.last_ticker)
        # Plotly will open in a browser tab by default
        fig.show()
        self._set_status("Opened interactive chart in browser.")

if __name__ == "__main__":
    app = StockAnalysisApp()
    app.mainloop()
