import matplotlib
matplotlib.use('TkAgg')  # Force GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Dict, Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class Visualizer:
    """Creates various charts and visualizations for stock analysis"""

    def __init__(self):
        # Set style; no global interactive enable
        plt.style.use('default')
        sns.set_palette("husl")
        # Enable interactive mode for proper window display
        plt.ion()

    def create_price_chart(self, df: pd.DataFrame, symbol: str) -> plt.Figure:
        """Create comprehensive price chart with moving averages"""
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12),
                                           gridspec_kw={'height_ratios': [3, 1, 1]})

        # Price and moving averages
        ax1.plot(df.index, df['Close'], label='Close Price', linewidth=2, color='black')
        ax1.plot(df.index, df['50_DMA'], label='50 DMA', alpha=0.7, color='blue')
        ax1.plot(df.index, df['200_DMA'], label='200 DMA', alpha=0.7, color='red')
        ax1.plot(df.index, df['4_YMA'], label='4Y MA', alpha=0.7, color='green')

        # Bollinger Bands
        if 'BB_Upper' in df.columns:
            ax1.fill_between(df.index, df['BB_Lower'], df['BB_Upper'],
                           alpha=0.1, color='gray', label='Bollinger Bands')
            ax1.plot(df.index, df['BB_Upper'], alpha=0.3, color='gray', linestyle='--')
            ax1.plot(df.index, df['BB_Lower'], alpha=0.3, color='gray', linestyle='--')

        # Golden/Death Cross markers
        if 'Golden_Cross' in df.columns:
            golden_crosses = df[df['Golden_Cross'] == True]
            if not golden_crosses.empty:
                ax1.scatter(golden_crosses.index, golden_crosses['Close'],
                          color='gold', s=100, marker='^', label='Golden Cross', zorder=5)

        if 'Death_Cross' in df.columns:
            death_crosses = df[df['Death_Cross'] == True]
            if not death_crosses.empty:
                ax1.scatter(death_crosses.index, death_crosses['Close'],
                          color='red', s=100, marker='v', label='Death Cross', zorder=5)

        ax1.set_title(f'{symbol} - Price Analysis', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # Volume
        ax2.bar(df.index, df['Volume'], alpha=0.6, color='lightblue')
        ax2.set_ylabel('Volume', fontsize=12)
        ax2.set_title('Trading Volume', fontsize=12)
        ax2.grid(True, alpha=0.3)

        # RSI
        if 'RSI' in df.columns:
            ax3.plot(df.index, df['RSI'], color='purple', linewidth=2)
            ax3.axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
            ax3.axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
            ax3.fill_between(df.index, 30, 70, alpha=0.1, color='gray')
            ax3.set_ylabel('RSI', fontsize=12)
            ax3.set_title('Relative Strength Index', fontsize=12)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            ax3.set_ylim(0, 100)

        plt.tight_layout()
        # Force rendering before returning
        fig.canvas.draw()
        return fig

    def create_macd_chart(self, df: pd.DataFrame, symbol: str) -> plt.Figure:
        """Create MACD chart"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8),
                                      gridspec_kw={'height_ratios': [2, 1]})

        # Price
        ax1.plot(df.index, df['Close'], label='Close Price', linewidth=2, color='black')
        ax1.set_title(f'{symbol} - MACD Analysis', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # MACD
        if all(col in df.columns for col in ['MACD', 'MACD_Signal', 'MACD_Histogram']):
            ax2.plot(df.index, df['MACD'], label='MACD', color='blue', linewidth=2)
            ax2.plot(df.index, df['MACD_Signal'], label='Signal', color='red', linewidth=2)
            ax2.bar(df.index, df['MACD_Histogram'], label='Histogram',
                   color='gray', alpha=0.6, width=1)
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
            ax2.set_ylabel('MACD', fontsize=12)
            ax2.set_title('MACD Indicator', fontsize=12)
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        # Force rendering before returning
        fig.canvas.draw()
        return fig

    def create_returns_distribution(self, df: pd.DataFrame, symbol: str) -> Optional[plt.Figure]:
        """Create returns distribution chart"""
        if 'Daily_Return' not in df.columns:
            return None

        returns = df['Daily_Return'].dropna()

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # Histogram
        ax1.hist(returns, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(returns.mean(), color='red', linestyle='--',
                   label=f'Mean: {returns.mean():.4f}')
        ax1.set_title('Returns Distribution', fontsize=14)
        ax1.set_xlabel('Daily Returns')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Q-Q plot
        from scipy import stats
        stats.probplot(returns, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normal Distribution)', fontsize=14)
        ax2.grid(True, alpha=0.3)

        # Box plot
        ax3.boxplot(returns, vert=True)
        ax3.set_title('Returns Box Plot', fontsize=14)
        ax3.set_ylabel('Daily Returns')
        ax3.grid(True, alpha=0.3)

        # Cumulative returns
        if 'Cumulative_Return' in df.columns:
            ax4.plot(df.index, df['Cumulative_Return'] * 100, linewidth=2, color='green')
            ax4.set_title('Cumulative Returns (%)', fontsize=14)
            ax4.set_ylabel('Cumulative Return (%)')
            ax4.grid(True, alpha=0.3)

        plt.suptitle(f'{symbol} - Returns Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        # Force rendering before returning
        if fig:
            fig.canvas.draw()
        return fig

    def create_volatility_chart(self, df: pd.DataFrame, symbol: str) -> plt.Figure:
        """Create volatility analysis chart"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8))

        # Price and volatility
        ax1_twin = ax1.twinx()

        ax1.plot(df.index, df['Close'], label='Close Price', color='black', linewidth=2)
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.set_title(f'{symbol} - Price vs Volatility', fontsize=16, fontweight='bold')

        if 'Volatility' in df.columns:
            ax1_twin.plot(df.index, df['Volatility'] * 100, label='Volatility (%)',
                         color='red', alpha=0.7, linewidth=2)
            ax1_twin.set_ylabel('Annualized Volatility (%)', fontsize=12)

        ax1.legend(loc='upper left')
        ax1_twin.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

        # Rolling volatility distribution
        if 'Volatility' in df.columns:
            volatility = df['Volatility'].dropna() * 100
            ax2.hist(volatility, bins=30, alpha=0.7, color='red', edgecolor='black')
            ax2.axvline(volatility.mean(), color='blue', linestyle='--',
                       label=f'Mean: {volatility.mean():.2f}%')
            ax2.set_title('Volatility Distribution', fontsize=14)
            ax2.set_xlabel('Annualized Volatility (%)')
            ax2.set_ylabel('Frequency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        # Force rendering before returning
        fig.canvas.draw()
        return fig

    def create_statistics_table(self, statistics: Dict, symbol: str) -> plt.Figure:
        """Create a visual statistics table"""
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.axis('tight')
        ax.axis('off')

        # Prepare data for table
        stats_data = []

        # Basic Statistics
        stats_data.extend([
            ['BASIC STATISTICS', ''],
            ['Mean Daily Return', f"{statistics.get('mean_return', 0):.4f} ({statistics.get('mean_return', 0)*100:.2f}%)"],
            ['Annualized Return', f"{statistics.get('annualized_return', 0)*100:.2f}%"],
            ['Annualized Volatility', f"{statistics.get('annualized_volatility', 0)*100:.2f}%"],
            ['Sharpe Ratio', f"{statistics.get('sharpe_ratio', 0):.3f}"],
            ['Sortino Ratio', f"{statistics.get('sortino_ratio', 0):.3f}"],
            ['Maximum Drawdown', f"{statistics.get('max_drawdown', 0)*100:.2f}%"],
            ['', ''],
        ])

        # Risk Metrics
        stats_data.extend([
            ['RISK METRICS', ''],
            ['VaR (95%)', f"{statistics.get('var_95', 0)*100:.2f}%"],
            ['VaR (99%)', f"{statistics.get('var_99', 0)*100:.2f}%"],
            ['Skewness', f"{statistics.get('skewness', 0):.3f}"],
            ['Kurtosis', f"{statistics.get('kurtosis', 0):.3f}"],
            ['', ''],
        ])

        # Moving Average Analysis
        stats_data.extend([
            ['MOVING AVERAGE ANALYSIS', ''],
            ['Price vs 50 DMA', f"{statistics.get('current_vs_50dma', 0):.2f}%"],
            ['Price vs 200 DMA', f"{statistics.get('current_vs_200dma', 0):.2f}%"],
            ['Price vs 4Y MA', f"{statistics.get('current_vs_4yma', 0):.2f}%"],
        ])

        # Create table
        table = ax.table(cellText=stats_data,
                        colLabels=['Metric', 'Value'],
                        cellLoc='left',
                        loc='center',
                        colWidths=[0.6, 0.4])

        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)

        # Style the table
        for i in range(len(stats_data)):
            if stats_data[i][0] in ['BASIC STATISTICS', 'RISK METRICS', 'MOVING AVERAGE ANALYSIS']:
                table[(i+1, 0)].set_facecolor('#4CAF50')
                table[(i+1, 1)].set_facecolor('#4CAF50')
                table[(i+1, 0)].set_text_props(weight='bold', color='white')
                table[(i+1, 1)].set_text_props(weight='bold', color='white')

        plt.title(f'{symbol} - Statistical Analysis Summary',
                 fontsize=16, fontweight='bold', pad=20)

        # Force rendering before returning
        fig.canvas.draw()
        return fig

    def create_interactive_chart(self, df: pd.DataFrame, symbol: str) -> go.Figure:
        """Create interactive Plotly chart"""
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(f'{symbol} Price & Moving Averages', 'Volume', 'RSI', 'MACD'),
            row_width=[0.2, 0.1, 0.1, 0.1]
        )

        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                name='Price'
            ),
            row=1, col=1
        )

        # Moving averages
        for ma, color in [('50_DMA', 'blue'), ('200_DMA', 'red'), ('4_YMA', 'green')]:
            if ma in df.columns:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df[ma], name=ma, line=dict(color=color)),
                    row=1, col=1
                )

        # Volume
        fig.add_trace(
            go.Bar(x=df.index, y=df['Volume'], name='Volume', marker=dict(color='#1f77b4')),
            row=2, col=1
        )

        # RSI
        if 'RSI' in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df['RSI'], name='RSI', line=dict(color='purple')),
                row=3, col=1
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

        # MACD
        if all(col in df.columns for col in ['MACD', 'MACD_Signal']):
            fig.add_trace(
                go.Scatter(x=df.index, y=df['MACD'], name='MACD', line=dict(color='blue')),
                row=4, col=1
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df['MACD_Signal'], name='Signal', line=dict(color='red')),
                row=4, col=1
            )
            # Add MACD Histogram if available
            if 'MACD_Histogram' in df.columns:
                fig.add_trace(
                    go.Bar(x=df.index, y=df['MACD_Histogram'], name='Histogram',
                          marker=dict(color='gray', opacity=1)),
                    row=4, col=1
                )

        fig.update_layout(
            title=f'{symbol} - Interactive Analysis',
            xaxis_rangeslider_visible=False,
            height=800,
            showlegend=True
        )

        return fig

    def save_chart(self, fig: plt.Figure, filename: str, dpi: int = 300):
        """Save matplotlib figure to file"""
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        print(f"Chart saved to {filename}")

    def show_all_charts(self, df: pd.DataFrame, statistics: Dict, symbol: str):
        """Create all charts for a symbol and return them without blocking"""
        charts = [
            self.create_price_chart(df, symbol),
            self.create_macd_chart(df, symbol),
            self.create_returns_distribution(df, symbol),
            self.create_volatility_chart(df, symbol),
            self.create_statistics_table(statistics, symbol)
        ]

        # Filter out None charts and ensure they are displayed properly
        valid_charts = [c for c in charts if c is not None]

        # Force display of all charts
        for chart in valid_charts:
            if chart is not None:
                # Make sure the figure is current and force display
                plt.figure(chart.number)
                plt.show(block=False)

        return valid_charts
