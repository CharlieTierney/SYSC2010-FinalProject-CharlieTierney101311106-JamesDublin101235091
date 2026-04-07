import tkinter as tk
from tkinter import ttk, messagebox
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.signal import butter, filtfilt, firwin, lfilter
import warnings
warnings.filterwarnings('ignore')

class DataAnalysisGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ECG/EMG Signal Analysis Tool")
        self.root.geometry("1400x900")
        
        # Data variables
        self.current_df = None
        self.selected_file_path = None
        self.x_column = None
        self.y_column = None
        self.current_filtered_y = None
        self.filter_type = None
        self.filter_params = {}
        
        # Create output directory if it doesn't exist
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
        
        # Right panel for graph and metrics
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(left_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 0: Preprocessing
        self.setup_preprocessing_tab()
        
        # Tab 1: Data Loading
        self.data_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.data_tab, text="1. Load Data")
        self.setup_data_tab()
        
        # Tab 2: Analysis Type
        self.analysis_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.analysis_tab, text="2. Analysis Type")
        self.setup_analysis_tab()
        
        # Tab 3: Filter Settings
        self.filter_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.filter_tab, text="3. Filters")
        self.setup_filter_tab()
        
        # Tab 4: Graph Settings
        self.graph_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.graph_tab, text="4. Graph Settings")
        self.setup_graph_tab()
        
        # Graph display area with metrics panel
        self.setup_graph_and_metrics_area(right_panel)
        
        # Initially disable ALL tabs except data loading
        self.set_tabs_state('disabled')
        self.notebook.tab(1, state='normal')
        self.notebook.tab(0, state='disabled')

    def setup_graph_and_metrics_area(self, parent):
        """Setup graph display and metrics panel"""
        paned = ttk.PanedWindow(parent, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True)
        
        graph_container = ttk.Frame(paned)
        paned.add(graph_container, weight=3)
        
        metrics_container = ttk.LabelFrame(paned, text="Signal Metrics", padding="10")
        paned.add(metrics_container, weight=1)
        
        self.graph_frame = ttk.LabelFrame(graph_container, text="Graph Preview", padding="10")
        self.graph_frame.pack(fill=tk.BOTH, expand=True)
        
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        toolbar_frame = ttk.Frame(self.graph_frame)
        toolbar_frame.pack(fill=tk.X)
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
        
        ttk.Button(self.graph_frame, text="Export Graph", command=self.export_graph).pack(pady=5)
        
        self.setup_metrics_display(metrics_container)
        
    def setup_metrics_display(self, parent):
        """Setup the metrics display panel"""
        metrics_frame = ttk.Frame(parent)
        metrics_frame.pack(fill=tk.BOTH, expand=True)
        
        metrics_frame.grid_columnconfigure(0, weight=1)
        metrics_frame.grid_columnconfigure(1, weight=1)
        metrics_frame.grid_columnconfigure(2, weight=1)
        
        # Metric 1: Mean
        mean_frame = ttk.LabelFrame(metrics_frame, text="Mean (μ)", padding="5")
        mean_frame.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        self.mean_value = tk.StringVar(value="--")
        ttk.Label(mean_frame, textvariable=self.mean_value, font=('Arial', 14, 'bold')).pack(expand=True)
        ttk.Label(mean_frame, text="Average value", font=('Arial', 8)).pack()
        
        # Metric 2: Standard Deviation
        std_frame = ttk.LabelFrame(metrics_frame, text="Standard Deviation (σ)", padding="5")
        std_frame.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.std_value = tk.StringVar(value="--")
        self.std_value_label = ttk.Label(std_frame, textvariable=self.std_value, font=('Arial', 14, 'bold'))
        self.std_value_label.pack(expand=True)
        ttk.Label(std_frame, text="Spread of data", font=('Arial', 8)).pack()
        
        # Metric 3: BPM (Heart Rate)
        bpm_frame = ttk.LabelFrame(metrics_frame, text="Heart Rate (BPM)", padding="5")
        bpm_frame.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")
        self.bpm_value = tk.StringVar(value="--")
        self.bpm_label = ttk.Label(bpm_frame, textvariable=self.bpm_value, font=('Arial', 14, 'bold'))
        self.bpm_label.pack(expand=True)
        ttk.Label(bpm_frame, text="Beats per minute", font=('Arial', 8)).pack()
        
        # Metric 4: RMS
        rms_frame = ttk.LabelFrame(metrics_frame, text="RMS (Root Mean Square)", padding="5")
        rms_frame.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        self.rms_value = tk.StringVar(value="--")
        self.rms_label = ttk.Label(rms_frame, textvariable=self.rms_value, font=('Arial', 14, 'bold'))
        self.rms_label.pack(expand=True)
        ttk.Label(rms_frame, text="Signal power", font=('Arial', 8)).pack()
        
        # Metric 5: Peak-to-Peak
        p2p_frame = ttk.LabelFrame(metrics_frame, text="Peak-to-Peak", padding="5")
        p2p_frame.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")
        self.p2p_value = tk.StringVar(value="--")
        self.p2p_value_label = ttk.Label(p2p_frame, textvariable=self.p2p_value, font=('Arial', 14, 'bold'))
        self.p2p_value_label.pack(expand=True)
        ttk.Label(p2p_frame, text="Maximum amplitude range", font=('Arial', 8)).pack()
        
        # Metric 6: RR Interval
        rr_frame = ttk.LabelFrame(metrics_frame, text="RR Interval", padding="5")
        rr_frame.grid(row=1, column=2, padx=5, pady=5, sticky="nsew")
        self.rr_value = tk.StringVar(value="--")
        ttk.Label(rr_frame, textvariable=self.rr_value, font=('Arial', 14, 'bold')).pack(expand=True)
        ttk.Label(rr_frame, text="Seconds between beats", font=('Arial', 8)).pack()
        
        info_frame = ttk.Frame(metrics_frame)
        info_frame.grid(row=2, column=0, columnspan=3, pady=10, sticky="ew")
        
        self.metrics_info = ttk.Label(info_frame, text="", font=('Arial', 8, 'italic'), foreground='gray')
        self.metrics_info.pack()
    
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
        
        self.column_frame = ttk.LabelFrame(self.data_tab, text="Column Selection", padding="10")
        self.column_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(self.column_frame, text="X-Axis (Time/Index):").pack(anchor=tk.W)
        self.x_column_combo = ttk.Combobox(self.column_frame, state='readonly', width=35)
        self.x_column_combo.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(self.column_frame, text="Y-Axis (Data):").pack(anchor=tk.W)
        self.y_column_combo = ttk.Combobox(self.column_frame, state='readonly', width=35)
        self.y_column_combo.pack(fill=tk.X)
        
        self.load_data_btn = ttk.Button(self.column_frame, text="Load Selected Data", 
                                        command=self.load_data, state='disabled')
        self.load_data_btn.pack(pady=10)

        button_frame = ttk.Frame(self.column_frame)
        button_frame.pack(fill=tk.X, pady=5)
    
        self.check_missing_btn = ttk.Button(button_frame, text="Check for Missing Values", 
                                        command=self.detect_missing_values, state='disabled')
        self.check_missing_btn.pack(side=tk.LEFT, padx=5)
        
        self.data_info = tk.Text(self.data_tab, height=6, wrap=tk.WORD)
        self.data_info.pack(fill=tk.X, padx=5, pady=5)
        
        self.refresh_file_list()
        
    def setup_analysis_tab(self):
        analysis_frame = ttk.LabelFrame(self.analysis_tab, text="Analysis Type", padding="10")
        analysis_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.analysis_type = tk.StringVar(value="time")
        ttk.Radiobutton(analysis_frame, text="Time Series", variable=self.analysis_type, 
                       value="time", command=self.on_analysis_type_change).pack(anchor=tk.W, pady=2)
        ttk.Radiobutton(analysis_frame, text="FFT (Frequency Domain)", variable=self.analysis_type, 
                       value="fft", command=self.on_analysis_type_change).pack(anchor=tk.W, pady=2)
        
        self.fft_frame = ttk.LabelFrame(self.analysis_tab, text="FFT Settings", padding="10")
        self.fft_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(self.fft_frame, text="Sampling Frequency (Hz):").pack(anchor=tk.W)
        self.sampling_freq = tk.DoubleVar(value=1000.0)
        ttk.Entry(self.fft_frame, textvariable=self.sampling_freq, width=15).pack(anchor=tk.W, pady=(0, 10))
        
        ttk.Label(self.fft_frame, text="FFT Window:").pack(anchor=tk.W)
        self.window_type = ttk.Combobox(self.fft_frame, values=['blackman', 'hanning', 'hamming', 'bartlett', 'boxcar'], 
                                        state='readonly', width=15)
        self.window_type.set('blackman')
        self.window_type.pack(anchor=tk.W)
        
    def setup_filter_tab(self):
        self.filter_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.filter_tab, text="Enable Filtering", variable=self.filter_enabled,
                       command=self.on_filter_toggle).pack(anchor=tk.W, padx=10, pady=10)
        
        self.filter_settings_frame = ttk.LabelFrame(self.filter_tab, text="Filter Settings", padding="10")
        self.filter_settings_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        ttk.Label(self.filter_settings_frame, text="Filter Type:").pack(anchor=tk.W)
        self.filter_type_var = tk.StringVar(value="lpf")
        filter_combo = ttk.Combobox(self.filter_settings_frame, textvariable=self.filter_type_var,
                                    values=['LPF (Low Pass)', 'HPF (High Pass)', 'BPF (Band Pass)'],
                                    state='readonly')
        filter_combo.pack(fill=tk.X, pady=(0, 10))
        filter_combo.bind('<<ComboboxSelected>>', self.on_filter_type_change)
        
        ttk.Label(self.filter_settings_frame, text="Filter Design:").pack(anchor=tk.W)
        self.filter_method = tk.StringVar(value="iir")
        ttk.Radiobutton(self.filter_settings_frame, text="IIR (Butterworth)", 
                       variable=self.filter_method, value="iir").pack(anchor=tk.W)
        ttk.Radiobutton(self.filter_settings_frame, text="FIR (Windowed)", 
                       variable=self.filter_method, value="fir").pack(anchor=tk.W, pady=(0, 10))
        
        self.filter_params_frame = ttk.Frame(self.filter_settings_frame)
        self.filter_params_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(self.filter_params_frame, text="Cutoff Frequency (Hz):").pack(anchor=tk.W)
        self.cutoff_freq = tk.DoubleVar(value=100.0)
        ttk.Entry(self.filter_params_frame, textvariable=self.cutoff_freq, width=15).pack(anchor=tk.W, pady=(0, 10))
        
        self.bpf_frame = ttk.Frame(self.filter_params_frame)
        ttk.Label(self.bpf_frame, text="Low Cutoff (Hz):").pack(anchor=tk.W)
        self.low_cutoff = tk.DoubleVar(value=50.0)
        ttk.Entry(self.bpf_frame, textvariable=self.low_cutoff, width=15).pack(anchor=tk.W, pady=(0, 5))
        
        ttk.Label(self.bpf_frame, text="High Cutoff (Hz):").pack(anchor=tk.W)
        self.high_cutoff = tk.DoubleVar(value=200.0)
        ttk.Entry(self.bpf_frame, textvariable=self.high_cutoff, width=15).pack(anchor=tk.W)
        
        ttk.Label(self.filter_params_frame, text="Filter Order:").pack(anchor=tk.W, pady=(10, 0))
        self.filter_order = tk.IntVar(value=4)
        ttk.Scale(self.filter_params_frame, from_=1, to=10, variable=self.filter_order, 
                 orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(5, 0))
        self.order_label = ttk.Label(self.filter_params_frame, text="Order: 4")
        self.order_label.pack(anchor=tk.W)
        
        def update_order_label(*args):
            self.order_label.config(text=f"Order: {self.filter_order.get()}")
        
        self.filter_order.trace('w', update_order_label)
        
        ttk.Button(self.filter_settings_frame, text="Apply Filter", command=self.apply_filter).pack(pady=10)
        
        self.bpf_frame.pack_forget()
        self.on_filter_type_change()
        
    def setup_graph_tab(self):
        ttk.Label(self.graph_tab, text="Graph Title:").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.graph_title = tk.StringVar(value="ECG/EMG Analysis")
        ttk.Entry(self.graph_tab, textvariable=self.graph_title, width=40).pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(self.graph_tab, text="X-Axis Label:").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.x_label = tk.StringVar(value="Time (s)")
        ttk.Entry(self.graph_tab, textvariable=self.x_label, width=40).pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(self.graph_tab, text="Y-Axis Label:").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.y_label = tk.StringVar(value="Amplitude (mV)")
        ttk.Entry(self.graph_tab, textvariable=self.y_label, width=40).pack(fill=tk.X, padx=10, pady=5)
        
        self.show_grid = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.graph_tab, text="Show Grid", variable=self.show_grid,
                       command=self.update_preview).pack(anchor=tk.W, padx=10, pady=5)
        
        ttk.Button(self.graph_tab, text="Update Graph", command=self.update_preview).pack(pady=10)
        
    def setup_preprocessing_tab(self):
        self.preprocess_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.preprocess_tab, text="0. Preprocessing")
        
        info_label = ttk.Label(self.preprocess_tab, 
                            text="Note: Load data first before using preprocessing",
                            font=('Arial', 9, 'italic'),
                            foreground='blue')
        info_label.pack(pady=5)
        
        baseline_frame = ttk.LabelFrame(self.preprocess_tab, text="Baseline Wander Correction", padding="10")
        baseline_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.enable_baseline_correction = tk.BooleanVar(value=False)
        ttk.Checkbutton(baseline_frame, text="Enable Baseline Wander Correction", 
                    variable=self.enable_baseline_correction,
                    command=self.on_preprocessing_change).pack(anchor=tk.W, pady=5)
        
        ttk.Label(baseline_frame, text="Correction Method:").pack(anchor=tk.W, pady=(10, 0))
        self.baseline_method = tk.StringVar(value="High-pass Filter")
        method_combo = ttk.Combobox(baseline_frame, textvariable=self.baseline_method,
                                    values=['High-pass Filter', 'Polynomial Fitting', 'Moving Average'],
                                    state='readonly')
        method_combo.pack(fill=tk.X, pady=5)
        method_combo.bind('<<ComboboxSelected>>', self.on_preprocessing_change)
        
        params_frame = ttk.Frame(baseline_frame)
        params_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(params_frame, text="Cutoff Frequency (Hz) for HPF:").pack(anchor=tk.W)
        self.baseline_cutoff = tk.DoubleVar(value=0.5)
        ttk.Entry(params_frame, textvariable=self.baseline_cutoff, width=15).pack(anchor=tk.W, pady=(0, 10))
        
        ttk.Label(params_frame, text="Polynomial Order (for fitting):").pack(anchor=tk.W)
        self.poly_order = tk.IntVar(value=3)
        poly_scale = ttk.Scale(params_frame, from_=1, to=10, variable=self.poly_order, orient=tk.HORIZONTAL)
        poly_scale.pack(fill=tk.X, pady=5)
        self.poly_order_label = ttk.Label(params_frame, text="Order: 3")
        self.poly_order_label.pack(anchor=tk.W)
        
        def update_poly_label(*args):
            self.poly_order_label.config(text=f"Order: {self.poly_order.get()}")
        
        self.poly_order.trace('w', update_poly_label)
        
        interpolate_frame = ttk.LabelFrame(self.preprocess_tab, text="Missing Value Interpolation", padding="10")
        interpolate_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.enable_interpolation = tk.BooleanVar(value=False)
        ttk.Checkbutton(interpolate_frame, text="Enable Missing Value Interpolation", 
                    variable=self.enable_interpolation,
                    command=self.on_preprocessing_change).pack(anchor=tk.W, pady=5)
        
        ttk.Label(interpolate_frame, text="Interpolation Method:").pack(anchor=tk.W, pady=(10, 0))
        self.interp_method = tk.StringVar(value="linear")
        interp_combo = ttk.Combobox(interpolate_frame, textvariable=self.interp_method,
                                    values=['linear', 'quadratic', 'cubic', 'nearest', 'zero', 'slinear'],
                                    state='readonly')
        interp_combo.pack(fill=tk.X, pady=5)
        interp_combo.bind('<<ComboboxSelected>>', self.on_preprocessing_change)
        
        ttk.Label(interpolate_frame, text="Max Gap to Fill (samples):").pack(anchor=tk.W)
        self.max_gap = tk.IntVar(value=100)
        gap_scale = ttk.Scale(interpolate_frame, from_=10, to=500, variable=self.max_gap, orient=tk.HORIZONTAL)
        gap_scale.pack(fill=tk.X, pady=5)
        self.max_gap_label = ttk.Label(interpolate_frame, text="Max Gap: 100 samples")
        self.max_gap_label.pack(anchor=tk.W)
        
        def update_gap_label(*args):
            self.max_gap_label.config(text=f"Max Gap: {self.max_gap.get()} samples")
        
        self.max_gap.trace('w', update_gap_label)
        
        button_frame = ttk.Frame(self.preprocess_tab)
        button_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(button_frame, text="Apply Preprocessing", 
                command=self.apply_preprocessing).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Reset to Original Data", 
                command=self.reset_to_original_data).pack(side=tk.LEFT, padx=5)
        
        self.preprocess_status = ttk.Label(self.preprocess_tab, text="", foreground='blue')
        self.preprocess_status.pack(pady=5)
        
        self.enable_preprocessing_controls(False)

    def refresh_file_list(self):
        self.file_listbox.delete(0, tk.END)
        csv_dir = "csv_data"
        
        if not os.path.exists(csv_dir):
            self.file_listbox.insert(tk.END, "Directory 'csv_data' not found!")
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
            self.data_info.insert(tk.END, f"Column names: {', '.join(columns[:5])}")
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
            
            self.set_tabs_state('normal')
            self.notebook.tab(0, state='normal')
            self.enable_preprocessing_controls(True)
            
            self.update_preview()
            
            messagebox.showinfo("Success", f"Data loaded successfully!\nX: {self.x_column}\nY: {self.y_column}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load data: {e}")
            
    def set_tabs_state(self, state):
        for i in range(1, self.notebook.index('end')):
            self.notebook.tab(i, state=state)
    
    def on_preprocessing_change(self, event=None):
        state = 'normal' if self.enable_baseline_correction.get() else 'disabled'
        for child in self.baseline_method.master.winfo_children():
            if isinstance(child, (ttk.Combobox, ttk.Entry, ttk.Scale)):
                child.config(state=state)
        
        state = 'normal' if self.enable_interpolation.get() else 'disabled'
        for child in self.interp_method.master.winfo_children():
            if isinstance(child, (ttk.Combobox, ttk.Scale)):
                child.config(state=state)
    
    def enable_preprocessing_controls(self, enabled):
        state = 'normal' if enabled else 'disabled'
        readonly_state = 'readonly' if enabled else 'disabled'
        
        if hasattr(self, 'enable_baseline_correction'):
            if enabled:
                self.enable_baseline_correction.set(False)
            for child in self.preprocess_tab.winfo_children():
                if isinstance(child, ttk.LabelFrame):
                    for subchild in child.winfo_children():
                        if isinstance(subchild, ttk.Checkbutton):
                            if enabled:
                                subchild.config(state='normal')
                            else:
                                subchild.config(state='disabled')
                        elif isinstance(subchild, ttk.Combobox):
                            subchild.config(state=readonly_state)
                        elif isinstance(subchild, (ttk.Entry, ttk.Scale)):
                            subchild.config(state=state)
                        elif isinstance(subchild, ttk.Button):
                            if subchild.cget('text') != 'Reset to Original Data':
                                subchild.config(state=state)
    
    def on_analysis_type_change(self):
        self.update_preview()
    
    def on_filter_toggle(self):
        state = 'normal' if self.filter_enabled.get() else 'disabled'
        for child in self.filter_settings_frame.winfo_children():
            if isinstance(child, (ttk.Button, ttk.Combobox, ttk.Entry, ttk.Scale)):
                child.config(state=state)
                
        if self.filter_enabled.get():
            self.apply_filter()
        else:
            self.current_filtered_y = None
            self.update_preview()
            
    def on_filter_type_change(self, event=None):
        filter_type = self.filter_type_var.get()
        
        if filter_type == 'BPF (Band Pass)':
            self.filter_params_frame.pack_forget()
            self.bpf_frame.pack(fill=tk.X)
        else:
            self.bpf_frame.pack_forget()
            self.filter_params_frame.pack(fill=tk.X)
            
    def apply_filter(self):
        if not self.filter_enabled.get() or self.y_data is None:
            return
            
        try:
            fs = self.sampling_freq.get()
            nyquist = fs / 2
            
            filter_type = self.filter_type_var.get()
            method = self.filter_method.get()
            order = self.filter_order.get()
            
            if filter_type == 'LPF (Low Pass)':
                cutoff = self.cutoff_freq.get()
                normalized_cutoff = cutoff / nyquist
                
                if method == 'iir':
                    b, a = butter(order, normalized_cutoff, btype='low')
                    self.current_filtered_y = filtfilt(b, a, self.y_data)
                else:
                    taps = firwin(order + 1, normalized_cutoff, window='hamming', pass_zero='lowpass')
                    self.current_filtered_y = lfilter(taps, 1.0, self.y_data)
                    
            elif filter_type == 'HPF (High Pass)':
                cutoff = self.cutoff_freq.get()
                normalized_cutoff = cutoff / nyquist
                
                if method == 'iir':
                    b, a = butter(order, normalized_cutoff, btype='high')
                    self.current_filtered_y = filtfilt(b, a, self.y_data)
                else:
                    taps = firwin(order + 1, normalized_cutoff, window='hamming', pass_zero='highpass')
                    self.current_filtered_y = lfilter(taps, 1.0, self.y_data)
                    
            else:
                low_cut = self.low_cutoff.get()
                high_cut = self.high_cutoff.get()
                normalized_low = low_cut / nyquist
                normalized_high = high_cut / nyquist
                
                if method == 'iir':
                    b, a = butter(order, [normalized_low, normalized_high], btype='band')
                    self.current_filtered_y = filtfilt(b, a, self.y_data)
                else:
                    taps = firwin(order + 1, [normalized_low, normalized_high], window='hamming', pass_zero='bandpass')
                    self.current_filtered_y = lfilter(taps, 1.0, self.y_data)
                    
            self.update_preview()
            
        except Exception as e:
            messagebox.showerror("Filter Error", f"Failed to apply filter: {e}")
            self.current_filtered_y = None
    
    def calculate_bpm(self, y_data, x_data, fs=None):
        if y_data is None or len(y_data) < 100:
            return None, None
        
        try:
            if fs is None and len(x_data) > 1:
                fs = 1.0 / np.mean(np.diff(x_data))
            elif fs is None:
                fs = 1000.0
            
            signal_data = y_data.copy()
            from scipy import signal as scipy_signal
            b, a = scipy_signal.butter(2, 0.5 / (fs/2), btype='high')
            signal_data = scipy_signal.filtfilt(b, a, signal_data)
            
            from scipy.signal import find_peaks
            
            height_threshold = np.max(signal_data) * 0.6
            min_distance = int(fs * 0.3)
            
            peaks, properties = find_peaks(signal_data, height=height_threshold,
                                          distance=min_distance, prominence=np.std(signal_data) * 0.5)
            
            if len(peaks) < 2:
                height_threshold = np.max(signal_data) * 0.4
                peaks, properties = find_peaks(signal_data, height=height_threshold,
                                              distance=min_distance, prominence=np.std(signal_data) * 0.3)
            
            if len(peaks) < 2:
                return None, None
            
            peak_times = x_data[peaks]
            rr_intervals = np.diff(peak_times)
            
            valid_intervals = rr_intervals[(rr_intervals >= 0.4) & (rr_intervals <= 1.5)]
            
            if len(valid_intervals) < 2:
                valid_intervals = rr_intervals
            
            avg_rr_interval = np.median(valid_intervals)
            bpm = 60.0 / avg_rr_interval
            
            return bpm, avg_rr_interval
            
        except Exception as e:
            print(f"BPM calculation error: {e}")
            return None, None
        
    def calculate_metrics(self, data):
        if data is None or len(data) == 0:
            return {'mean': None, 'std': None, 'rms': None, 'peak_to_peak': None}
        
        clean_data = data[~np.isnan(data)]
        
        if len(clean_data) == 0:
            return {'mean': None, 'std': None, 'rms': None, 'peak_to_peak': None}
        
        mean_val = np.mean(clean_data)
        std_val = np.std(clean_data)
        rms_val = np.sqrt(np.mean(clean_data**2))
        peak_to_peak_val = np.max(clean_data) - np.min(clean_data)
        
        return {'mean': mean_val, 'std': std_val, 'rms': rms_val, 'peak_to_peak': peak_to_peak_val}
    
    def update_metrics_display(self, data, is_fft_mode=False):
        metrics = self.calculate_metrics(data)
        
        if metrics['mean'] is not None:
            self.mean_value.set(f"{metrics['mean']:.4f}")
        else:
            self.mean_value.set("--")
        
        if metrics['std'] is not None:
            self.std_value.set(f"{metrics['std']:.4f}")
        else:
            self.std_value.set("--")
        
        if not is_fft_mode and hasattr(self, 'x_data') and self.x_data is not None:
            bpm, rr_interval = self.calculate_bpm(data, self.x_data)
            
            if bpm is not None:
                self.bpm_value.set(f"{bpm:.1f}")
                if bpm < 60:
                    self.bpm_label.config(foreground='blue')
                elif bpm < 100:
                    self.bpm_label.config(foreground='green')
                elif bpm < 120:
                    self.bpm_label.config(foreground='orange')
                else:
                    self.bpm_label.config(foreground='red')
            else:
                self.bpm_value.set("--")
                self.bpm_label.config(foreground='gray')
            
            if rr_interval is not None:
                self.rr_value.set(f"{rr_interval:.3f} s")
            else:
                self.rr_value.set("--")
        else:
            self.bpm_value.set("N/A")
            self.rr_value.set("N/A")
            self.bpm_label.config(foreground='gray')
        
        if is_fft_mode:
            self.rms_value.set("N/A")
            self.p2p_value.set("N/A")
            self.rms_label.config(foreground='gray')
            self.p2p_value_label.config(foreground='gray')
            self.metrics_info.config(text="BPM, RMS and Peak-to-Peak are only available in Time Series mode")
        else:
            if metrics['rms'] is not None:
                self.rms_value.set(f"{metrics['rms']:.4f}")
            else:
                self.rms_value.set("--")
            
            if metrics['peak_to_peak'] is not None:
                self.p2p_value.set(f"{metrics['peak_to_peak']:.4f}")
            else:
                self.p2p_value.set("--")
            
            self.rms_label.config(foreground='black')
            self.metrics_info.config(text="")
        
        self.update_metric_colors(metrics)
    
    def update_metric_colors(self, metrics):
        std_label = self.std_value_label
        p2p_label = self.p2p_value_label
        
        if metrics['std'] is not None:
            if metrics['std'] < 0.1 * abs(metrics['mean']) if metrics['mean'] != 0 else metrics['std'] < 0.1:
                std_label.config(foreground='green')
            elif metrics['std'] < 0.5 * abs(metrics['mean']) if metrics['mean'] != 0 else metrics['std'] < 0.5:
                std_label.config(foreground='orange')
            else:
                std_label.config(foreground='red')
        else:
            std_label.config(foreground='black')
        
        if metrics['peak_to_peak'] is not None and metrics['mean'] is not None:
            relative_peak = metrics['peak_to_peak'] / (abs(metrics['mean']) + 1e-10)
            if relative_peak < 5:
                p2p_label.config(foreground='green')
            elif relative_peak < 10:
                p2p_label.config(foreground='orange')
            else:
                p2p_label.config(foreground='red')
        elif hasattr(self, 'analysis_type') and not self.analysis_type.get() == 'fft':
            p2p_label.config(foreground='black')
    
    def update_preview(self):
        if self.x_data is None or self.y_data is None:
            return
            
        self.ax.clear()
        
        y_to_plot = self.current_filtered_y if self.filter_enabled.get() and self.current_filtered_y is not None else self.y_data
        is_fft_mode = (self.analysis_type.get() == 'fft')
        
        if not is_fft_mode:
            self.ax.plot(self.x_data, y_to_plot, 'b-', linewidth=1, label='Data')
            
            if self.filter_enabled.get() and self.current_filtered_y is not None:
                self.ax.plot(self.x_data, self.y_data, 'r-', linewidth=0.5, alpha=0.5, label='Original')
                self.ax.legend()
                
            self.ax.set_xlabel(self.x_label.get())
            self.ax.set_ylabel(self.y_label.get())
            self.update_metrics_display(y_to_plot, is_fft_mode=False)
        else:
            fs = self.sampling_freq.get()
            n = len(y_to_plot)
            
            window_dict = {
                'blackman': np.blackman, 'hanning': np.hanning, 'hamming': np.hamming,
                'bartlett': np.bartlett, 'boxcar': np.ones
            }
            
            window_func = window_dict.get(self.window_type.get(), np.blackman)
            window = window_func(n)
            y_windowed = y_to_plot * window
            
            fft_vals = np.fft.fft(y_windowed)
            fft_mag = np.abs(fft_vals[:n//2]) * 2 / n
            freqs = np.fft.fftfreq(n, 1/fs)[:n//2]
            
            self.ax.semilogy(freqs, fft_mag, 'b-', linewidth=1)
            self.ax.set_xlabel('Frequency (Hz)')
            self.ax.set_ylabel('Magnitude')
            self.ax.set_xlim([0, fs/2])
            
            if self.filter_enabled.get():
                filter_type = self.filter_type_var.get()
                if filter_type == 'LPF (Low Pass)':
                    self.ax.axvline(self.cutoff_freq.get(), color='r', linestyle='--', label=f"Cutoff: {self.cutoff_freq.get()} Hz")
                    self.ax.legend()
                elif filter_type == 'HPF (High Pass)':
                    self.ax.axvline(self.cutoff_freq.get(), color='r', linestyle='--', label=f"Cutoff: {self.cutoff_freq.get()} Hz")
                    self.ax.legend()
                elif filter_type == 'BPF (Band Pass)':
                    self.ax.axvline(self.low_cutoff.get(), color='r', linestyle='--', alpha=0.5)
                    self.ax.axvline(self.high_cutoff.get(), color='r', linestyle='--', alpha=0.5, label=f"Band: {self.low_cutoff.get()}-{self.high_cutoff.get()} Hz")
                    self.ax.legend()
            
            self.update_metrics_display(y_to_plot, is_fft_mode=True)
        
        self.ax.set_title(self.graph_title.get())
        if self.show_grid.get():
            self.ax.grid(True, alpha=0.3)
        
        self.ax.tick_params(labelsize=9)
        self.fig.tight_layout()
        self.canvas.draw()
    
    def correct_baseline_wander(self, y_data, x_data):
        if not self.enable_baseline_correction.get():
            return y_data
        
        method = self.baseline_method.get()
        
        if method == 'High-pass Filter':
            fs = 1.0 / np.mean(np.diff(x_data))
            cutoff = self.baseline_cutoff.get()
            nyquist = fs / 2
            normalized_cutoff = cutoff / nyquist
            
            b, a = butter(4, normalized_cutoff, btype='high')
            corrected = filtfilt(b, a, y_data)
        elif method == 'Polynomial Fitting':
            order = self.poly_order.get()
            coeffs = np.polyfit(x_data, y_data, order)
            baseline = np.polyval(coeffs, x_data)
            corrected = y_data - baseline
        else:
            window_size = int(len(y_data) / 50)
            if window_size < 3:
                window_size = 3
            if window_size % 2 == 0:
                window_size += 1
            baseline = np.convolve(y_data, np.ones(window_size)/window_size, mode='same')
            corrected = y_data - baseline
        
        return corrected
    
    def interpolate_missing_values(self, y_data):
        """Interpolate missing values (NaN) in the signal."""
        if not self.enable_interpolation.get():
            return y_data
        
        # Force a writable copy
        data = np.array(y_data, copy=True)
        
        # Ensure the array is writable
        data.setflags(write=True)
        
        # Find missing values
        missing_mask = np.isnan(data)
        
        if not np.any(missing_mask):
            self.preprocess_status.config(text="No missing values found", foreground='green')
            return data
        
        missing_count = np.sum(missing_mask)
        self.preprocess_status.config(text=f"Found {missing_count} missing values", foreground='orange')
        
        # Get indices of valid data
        valid_indices = np.where(~missing_mask)[0]
        valid_values = data[valid_indices]
        missing_indices = np.where(missing_mask)[0]
        method = self.interp_method.get()
        
        try:
            from scipy import interpolate
            
            if len(valid_indices) > 1:
                f = interpolate.interp1d(valid_indices, valid_values, kind=method, 
                                        bounds_error=False, fill_value='extrapolate')
                interpolated_values = f(missing_indices)
                data[missing_indices] = interpolated_values
                
                self.preprocess_status.config(
                    text=f"Successfully interpolated {missing_count} missing values using {method} method",
                    foreground='green')
            else:
                self.preprocess_status.config(text="Not enough valid data points for interpolation", foreground='red')
        except Exception as e:
            self.preprocess_status.config(text=f"Interpolation error: {str(e)}", foreground='red')
        
        return data
    
    def apply_preprocessing(self):
        if not hasattr(self, 'y_data') or self.y_data is None:
            messagebox.showwarning("Warning", "No data loaded. Please load data first.")
            return
        
        try:
            self.preprocess_status.config(text="Applying preprocessing...", foreground='blue')
            self.root.update_idletasks()
            
            processed_y = self.y_data.copy()
            
            if self.enable_interpolation.get():
                processed_y = self.interpolate_missing_values(processed_y)
            
            if self.enable_baseline_correction.get():
                processed_y = self.correct_baseline_wander(processed_y, self.x_data)
            
            self.y_data = processed_y
            self.current_filtered_y = None
            self.update_preview()
            
            messagebox.showinfo("Success", "Preprocessing completed successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Preprocessing failed: {str(e)}")
            self.preprocess_status.config(text="Preprocessing failed", foreground='red')
    
    def reset_to_original_data(self):
        if hasattr(self, 'original_y_data'):
            self.y_data = self.original_y_data.copy()
            self.x_data = self.original_x_data.copy()
            self.current_filtered_y = None
            self.enable_baseline_correction.set(False)
            self.enable_interpolation.set(False)
            self.update_preview()
            self.preprocess_status.config(text="Reset to original data", foreground='blue')
            messagebox.showinfo("Reset Complete", "Data has been reset to original state")
    
    def detect_missing_values(self):
        if self.y_data is None:
            return
        
        missing_count = np.isnan(self.y_data).sum()
        if missing_count > 0:
            percentage = (missing_count / len(self.y_data)) * 100
            messagebox.showinfo("Missing Values Detected", 
                            f"Found {missing_count} missing values ({percentage:.2f}% of data).\n"
                            f"Go to the Preprocessing tab to interpolate them.")
        else:
            messagebox.showinfo("No Missing Values", "No missing values detected in the data.")
    
    def export_graph(self):
        if self.x_data is None:
            messagebox.showwarning("Warning", "No data to export")
            return
        
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = "".join(c for c in self.graph_title.get() if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_title = safe_title.replace(' ', '_')
        filename = f"{safe_title}_{timestamp}.png"
        
        if not os.path.exists("output_dir"):
            os.makedirs("output_dir")
        
        file_path = os.path.join("output_dir", filename)
        
        try:
            self.fig.savefig(file_path, dpi=300, bbox_inches='tight')
            messagebox.showinfo("Success", f"Graph saved to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save graph: {e}")

def ecg_main():
    root = tk.Tk()
    app = DataAnalysisGUI(root)
    
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    ecg_main()