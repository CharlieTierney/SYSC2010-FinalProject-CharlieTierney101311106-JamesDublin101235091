import tkinter as tk
from tkinter import ttk, messagebox
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import warnings
warnings.filterwarnings('ignore')

class GenericSignalAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("Generic Signal Analysis Tool")
        self.root.geometry("1400x900")
        
        # Data variables
        self.current_df = None
        self.selected_file_path = None
        self.x_column = None
        self.y_column = None
        self.x_data = None
        self.y_data = None
        self.original_y_data = None
        self.original_x_data = None
        
        # Create output directory
        if not os.path.exists("output_dir"):
            os.makedirs("output_dir")
        
        # Setup UI
        self.setup_ui()
        
    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel for controls
        left_panel = ttk.Frame(main_frame, width=400)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Right panel for graph
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(left_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 0: Data Loading
        self.data_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.data_tab, text="1. Load Data")
        self.setup_data_tab()
        
        # Tab 1: Preprocessing
        self.preprocess_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.preprocess_tab, text="2. Preprocessing")
        self.setup_preprocessing_tab()
        
        # Tab 2: Graph Settings
        self.graph_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.graph_tab, text="3. Graph Settings")
        self.setup_graph_tab()
        
        # Graph display area
        self.setup_graph_area(right_panel)
        
        # Initially disable preprocessing tab
        self.notebook.tab(1, state='disabled')
        
    def setup_data_tab(self):
        # File selection frame
        file_frame = ttk.LabelFrame(self.data_tab, text="CSV File Selection", padding="10")
        file_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        ttk.Label(file_frame, text="Available CSV Files:").pack(anchor=tk.W, pady=(0, 5))
        
        list_frame = ttk.Frame(file_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        self.file_listbox = tk.Listbox(list_frame, height=8)
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.file_listbox.yview)
        self.file_listbox.configure(yscrollcommand=scrollbar.set)
        
        self.file_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.file_listbox.bind('<<ListboxSelect>>', self.on_file_select)
        
        ttk.Button(file_frame, text="Refresh File List", command=self.refresh_file_list).pack(pady=5)
        
        column_frame = ttk.LabelFrame(self.data_tab, text="Column Selection", padding="10")
        column_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(column_frame, text="X-Axis (Time/Index):").pack(anchor=tk.W)
        self.x_column_combo = ttk.Combobox(column_frame, state='readonly', width=35)
        self.x_column_combo.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(column_frame, text="Y-Axis (Signal):").pack(anchor=tk.W)
        self.y_column_combo = ttk.Combobox(column_frame, state='readonly', width=35)
        self.y_column_combo.pack(fill=tk.X)
        
        self.load_data_btn = ttk.Button(column_frame, text="Load Selected Data", 
                                        command=self.load_data, state='disabled')
        self.load_data_btn.pack(pady=10)
        
        self.data_info = tk.Text(self.data_tab, height=6, wrap=tk.WORD)
        self.data_info.pack(fill=tk.X, padx=5, pady=5)
        
        self.refresh_file_list()
        
    def setup_preprocessing_tab(self):
        self.preprocess_info = ttk.Label(self.preprocess_tab, 
                                         text="Load data first to enable preprocessing",
                                         font=('Arial', 9, 'italic'),
                                         foreground='red')
        self.preprocess_info.pack(pady=5)
        
        interpolate_frame = ttk.LabelFrame(self.preprocess_tab, text="Missing Value Interpolation", padding="10")
        interpolate_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.enable_interpolation = tk.BooleanVar(value=False)
        self.interp_checkbox = ttk.Checkbutton(interpolate_frame, text="Enable Missing Value Interpolation", 
                                               variable=self.enable_interpolation)
        self.interp_checkbox.pack(anchor=tk.W, pady=5)
        
        ttk.Label(interpolate_frame, text="Interpolation Method:").pack(anchor=tk.W, pady=(10, 0))
        self.interp_method = tk.StringVar(value="linear")
        self.interp_combo = ttk.Combobox(interpolate_frame, textvariable=self.interp_method,
                                         values=['linear', 'quadratic', 'cubic', 'nearest'],
                                         state='readonly')
        self.interp_combo.pack(fill=tk.X, pady=5)
        
        ttk.Label(interpolate_frame, text="Max Gap to Fill (samples):").pack(anchor=tk.W)
        self.max_gap = tk.IntVar(value=50)
        self.gap_scale = ttk.Scale(interpolate_frame, from_=10, to=200, variable=self.max_gap, orient=tk.HORIZONTAL)
        self.gap_scale.pack(fill=tk.X, pady=5)
        self.max_gap_label = ttk.Label(interpolate_frame, text="Max Gap: 50 samples")
        self.max_gap_label.pack(anchor=tk.W)
        
        def update_gap_label(*args):
            self.max_gap_label.config(text=f"Max Gap: {self.max_gap.get()} samples")
        
        self.max_gap.trace('w', update_gap_label)
        
        self.apply_btn = ttk.Button(self.preprocess_tab, text="Apply Interpolation", 
                                    command=self.apply_interpolation, state='disabled')
        self.apply_btn.pack(pady=10)
        
        self.preprocess_status = ttk.Label(self.preprocess_tab, text="", foreground='blue')
        self.preprocess_status.pack(pady=5)
        
    def setup_graph_tab(self):
        ttk.Label(self.graph_tab, text="Graph Title:").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.graph_title = tk.StringVar(value="Signal Analysis")
        ttk.Entry(self.graph_tab, textvariable=self.graph_title, width=40).pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(self.graph_tab, text="X-Axis Label:").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.x_label = tk.StringVar(value="Time (s)")
        ttk.Entry(self.graph_tab, textvariable=self.x_label, width=40).pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(self.graph_tab, text="Y-Axis Label:").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.y_label = tk.StringVar(value="Amplitude")
        ttk.Entry(self.graph_tab, textvariable=self.y_label, width=40).pack(fill=tk.X, padx=10, pady=5)
        
        self.show_grid = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.graph_tab, text="Show Grid", variable=self.show_grid,
                       command=self.update_graph).pack(anchor=tk.W, padx=10, pady=5)
        
        ttk.Button(self.graph_tab, text="Update Graph", command=self.update_graph).pack(pady=10)
        
    def setup_graph_area(self, parent):
        paned = ttk.PanedWindow(parent, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True)
        
        graph_container = ttk.Frame(paned)
        paned.add(graph_container, weight=3)
        
        self.graph_frame = ttk.LabelFrame(graph_container, text="Signal Preview", padding="10")
        self.graph_frame.pack(fill=tk.BOTH, expand=True)
        
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        toolbar_frame = ttk.Frame(self.graph_frame)
        toolbar_frame.pack(fill=tk.X)
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
        
        ttk.Button(self.graph_frame, text="Export Graph", command=self.export_graph).pack(pady=5)
        
        metrics_container = ttk.LabelFrame(paned, text="Signal Metrics", padding="10")
        paned.add(metrics_container, weight=1)
        self.setup_metrics_display(metrics_container)
        
    def setup_metrics_display(self, parent):
        metrics_frame = ttk.Frame(parent)
        metrics_frame.pack(fill=tk.BOTH, expand=True)
        
        metrics_frame.grid_columnconfigure(0, weight=1)
        metrics_frame.grid_columnconfigure(1, weight=1)
        
        mean_frame = ttk.LabelFrame(metrics_frame, text="Mean (μ)", padding="5")
        mean_frame.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.mean_value = tk.StringVar(value="--")
        ttk.Label(mean_frame, textvariable=self.mean_value, font=('Arial', 14, 'bold')).pack(expand=True)
        
        std_frame = ttk.LabelFrame(metrics_frame, text="Standard Deviation (σ)", padding="5")
        std_frame.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.std_value = tk.StringVar(value="--")
        ttk.Label(std_frame, textvariable=self.std_value, font=('Arial', 14, 'bold')).pack(expand=True)
        
        min_frame = ttk.LabelFrame(metrics_frame, text="Minimum Value", padding="5")
        min_frame.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        self.min_value = tk.StringVar(value="--")
        ttk.Label(min_frame, textvariable=self.min_value, font=('Arial', 14, 'bold')).pack(expand=True)
        
        max_frame = ttk.LabelFrame(metrics_frame, text="Maximum Value", padding="5")
        max_frame.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")
        self.max_value = tk.StringVar(value="--")
        ttk.Label(max_frame, textvariable=self.max_value, font=('Arial', 14, 'bold')).pack(expand=True)
        
        slope_frame = ttk.LabelFrame(metrics_frame, text="Trend Slope (Overall)", padding="5")
        slope_frame.grid(row=2, column=0, columnspan=2, padx=5, pady=5, sticky="nsew")
        self.slope_value = tk.StringVar(value="--")
        ttk.Label(slope_frame, textvariable=self.slope_value, font=('Arial', 14, 'bold')).pack(expand=True)
        ttk.Label(slope_frame, text="Positive = Increasing, Negative = Decreasing", font=('Arial', 8)).pack()
        
    def refresh_file_list(self):
        self.file_listbox.delete(0, tk.END)
        csv_dir = "csv_data"
        
        if not os.path.exists(csv_dir):
            os.makedirs(csv_dir)
            self.file_listbox.insert(tk.END, "Created 'csv_data' directory - add CSV files")
            return
            
        csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
        
        if not csv_files:
            self.file_listbox.insert(tk.END, "No CSV files found")
        else:
            for f in csv_files:
                self.file_listbox.insert(tk.END, f)
                
    def on_file_select(self, event):
        selection = self.file_listbox.curselection()
        if not selection:
            return
            
        filename = self.file_listbox.get(selection[0])
        file_path = os.path.join("csv_data", filename)
        
        try:
            self.current_df = pd.read_csv(file_path)
            self.selected_file_path = file_path
            
            columns = self.current_df.columns.tolist()
            self.x_column_combo['values'] = columns
            self.y_column_combo['values'] = columns
            
            self.load_data_btn.config(state='normal')
            
            self.data_info.delete(1.0, tk.END)
            self.data_info.insert(1.0, f"File: {filename}\n")
            self.data_info.insert(tk.END, f"Rows: {len(self.current_df)}\n")
            self.data_info.insert(tk.END, f"Columns: {len(columns)}\n")
            self.data_info.insert(tk.END, f"Columns: {', '.join(columns[:5])}")
            if len(columns) > 5:
                self.data_info.insert(tk.END, f"...")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file: {e}")
            
    def load_data(self):
        if self.current_df is None:
            messagebox.showwarning("Warning", "Please select a file first")
            return
            
        self.x_column = self.x_column_combo.get()
        self.y_column = self.y_column_combo.get()
        
        if not self.x_column or not self.y_column:
            messagebox.showwarning("Warning", "Please select both X and Y columns")
            return
            
        try:
            self.x_data = self.current_df[self.x_column].values
            self.y_data = self.current_df[self.y_column].values
            
            self.original_y_data = self.y_data.copy()
            self.original_x_data = self.x_data.copy()
            
            self.x_label.set(self.x_column)
            self.y_label.set(self.y_column)
            
            self.notebook.tab(1, state='normal')
            self.preprocess_info.config(text="Preprocessing ready", foreground='green')
            self.apply_btn.config(state='normal')
            
            self.update_metrics()
            self.update_graph()
            
            messagebox.showinfo("Success", f"Data loaded successfully!\nX: {self.x_column}\nY: {self.y_column}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load data: {e}")
            
    def interpolate_missing_values(self):
        if self.y_data is None:
            return False
        
        self.y_data = np.array(self.y_data, copy=True)
        
        missing_mask = np.isnan(self.y_data)
        
        if not np.any(missing_mask):
            self.preprocess_status.config(text="No missing values found", foreground='green')
            return False
        
        missing_count = np.sum(missing_mask)
        self.preprocess_status.config(text=f"Found {missing_count} missing values, interpolating...", foreground='blue')
        self.root.update_idletasks()
        
        valid_indices = np.where(~missing_mask)[0]
        valid_values = self.y_data[valid_indices]
        missing_indices = np.where(missing_mask)[0]
        method = self.interp_method.get()
        
        try:
            from scipy import interpolate
            
            if len(valid_indices) > 1:
                f = interpolate.interp1d(valid_indices, valid_values, kind=method, 
                                        bounds_error=False, fill_value='extrapolate')
                interpolated_values = f(missing_indices)
                self.y_data[missing_indices] = interpolated_values
                
                self.preprocess_status.config(
                    text=f"Successfully interpolated {missing_count} missing values using {method} method",
                    foreground='green')
                
                self.update_metrics()
                self.update_graph()
                return True
            else:
                self.preprocess_status.config(text="Not enough valid data points for interpolation", foreground='red')
                return False
        except Exception as e:
            self.preprocess_status.config(text=f"Interpolation error: {str(e)}", foreground='red')
            return False
            
    def apply_interpolation(self):
        if self.y_data is None:
            messagebox.showwarning("Warning", "No data loaded. Please load data first.")
            return
        
        if not self.enable_interpolation.get():
            messagebox.showwarning("Warning", "Please enable interpolation first.")
            return
        
        if self.interpolate_missing_values():
            messagebox.showinfo("Success", "Interpolation completed successfully!")
            
    def calculate_metrics(self):
        if self.y_data is None or len(self.y_data) == 0:
            return None
        
        clean_data = self.y_data[~np.isnan(self.y_data)]
        
        if len(clean_data) == 0:
            return None
        
        mean_val = np.mean(clean_data)
        std_val = np.std(clean_data)
        min_val = np.min(clean_data)
        max_val = np.max(clean_data)
        
        valid_indices = ~np.isnan(self.y_data)
        x_clean = self.x_data[valid_indices]
        y_clean = self.y_data[valid_indices]
        
        if len(x_clean) > 1:
            slope = np.polyfit(x_clean, y_clean, 1)[0]
        else:
            slope = 0
        
        return {'mean': mean_val, 'std': std_val, 'min': min_val, 'max': max_val, 'slope': slope}
    
    def update_metrics(self):
        metrics = self.calculate_metrics()
        
        if metrics:
            self.mean_value.set(f"{metrics['mean']:.4f}")
            self.std_value.set(f"{metrics['std']:.4f}")
            self.min_value.set(f"{metrics['min']:.4f}")
            self.max_value.set(f"{metrics['max']:.4f}")
            
            slope = metrics['slope']
            slope_text = f"{slope:.6f} units/second"
            if slope > 0:
                slope_text = f"📈 {slope_text} (Increasing)"
            elif slope < 0:
                slope_text = f"📉 {slope_text} (Decreasing)"
            else:
                slope_text = f"➡️ {slope_text} (Stable)"
            
            self.slope_value.set(slope_text)
        else:
            self.mean_value.set("--")
            self.std_value.set("--")
            self.min_value.set("--")
            self.max_value.set("--")
            self.slope_value.set("--")
            
    def update_graph(self):
        if self.x_data is None or self.y_data is None:
            return
            
        self.ax.clear()
        
        self.ax.plot(self.x_data, self.y_data, 'b-', linewidth=1.5, label='Signal')
        
        missing_mask = np.isnan(self.y_data)
        if np.any(missing_mask):
            missing_x = self.x_data[missing_mask]
            missing_y = np.zeros_like(missing_x)
            self.ax.scatter(missing_x, [self.ax.get_ylim()[0]] * len(missing_x), 
                          color='red', s=50, marker='x', label='Missing Values', zorder=5)
        
        if len(self.y_data[~np.isnan(self.y_data)]) > 1:
            valid_mask = ~np.isnan(self.y_data)
            x_clean = self.x_data[valid_mask]
            y_clean = self.y_data[valid_mask]
            
            if len(x_clean) > 1:
                slope, intercept = np.polyfit(x_clean, y_clean, 1)
                trend_line = slope * self.x_data + intercept
                self.ax.plot(self.x_data, trend_line, 'r--', linewidth=1, alpha=0.7, label=f'Trend (slope={slope:.4f})')
        
        self.ax.set_xlabel(self.x_label.get())
        self.ax.set_ylabel(self.y_label.get())
        self.ax.set_title(self.graph_title.get())
        self.ax.legend()
        
        if self.show_grid.get():
            self.ax.grid(True, alpha=0.3)
            
        self.fig.tight_layout()
        self.canvas.draw()
        
    def export_graph(self):
        if self.x_data is None:
            messagebox.showwarning("Warning", "No data to export")
            return
        
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = "".join(c for c in self.graph_title.get() if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_title = safe_title.replace(' ', '_')
        filename = f"{safe_title}_{timestamp}.png"
        
        file_path = os.path.join("output_dir", filename)
        
        try:
            self.fig.savefig(file_path, dpi=300, bbox_inches='tight')
            messagebox.showinfo("Success", f"Graph saved to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save graph: {e}")

def misc_main():
    root = tk.Tk()
    app = GenericSignalAnalyzer(root)
    
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    misc_main()