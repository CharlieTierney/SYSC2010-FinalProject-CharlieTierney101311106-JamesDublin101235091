import tkinter as tk
from tkinter import ttk, messagebox
import os
import pandas as pd
import numpy as np

def select_csv_and_columns_gui():
    """
    Interactive GUI for selecting a CSV file and choosing X/Y axis columns.
    Combines file selection and column selection into a single interface.
    """
    # Define the subdirectory path
    csv_dir = "csv_data"
    
    # Check if directory exists
    if not os.path.exists(csv_dir):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Error", f"The directory '{csv_dir}' does not exist.")
        return None, None
    
    if not os.path.isdir(csv_dir):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Error", f"'{csv_dir}' is not a directory.")
        return None, None
    
    # Get CSV files
    try:
        all_files = os.listdir(csv_dir)
        csv_files = []
        for f in all_files:
            file_path = os.path.join(csv_dir, f)
            if os.path.isfile(file_path) and f.lower().endswith('.csv'):
                file_size = os.path.getsize(file_path) / 1024
                csv_files.append((f, file_path, file_size))
        
        if not csv_files:
            root = tk.Tk()
            root.withdraw()
            messagebox.showwarning("No Files", f"No CSV files found in '{csv_dir}'")
            return None, None
        
        class CSVSelectorGUI:
            def __init__(self, master, csv_files_list):
                self.master = master
                self.csv_files = csv_files_list
                self.current_df = None
                self.selected_file_path = None
                self.selected_x_column = None
                self.selected_y_column = None
                
                self.setup_ui()
                self.populate_file_list()
            
            def setup_ui(self):
                self.master.title("CSV Data Selector")
                self.master.geometry("700x600")
                self.master.resizable(True, True)
                
                # Main container with padding
                main_frame = ttk.Frame(self.master, padding="10")
                main_frame.pack(fill=tk.BOTH, expand=True)
                
                # File selection section
                file_section = ttk.LabelFrame(main_frame, text="Step 1: Select CSV File", padding="10")
                file_section.pack(fill=tk.X, pady=(0, 10))
                
                # File list frame with scrollbar
                file_list_frame = ttk.Frame(file_section)
                file_list_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
                
                # Create treeview for file list
                columns = ('#', 'Filename', 'Size (KB)')
                self.file_tree = ttk.Treeview(file_list_frame, columns=columns, show='headings', height=6)
                
                self.file_tree.heading('#', text='#')
                self.file_tree.heading('Filename', text='Filename')
                self.file_tree.heading('Size (KB)', text='Size (KB)')
                
                self.file_tree.column('#', width=50, anchor='center')
                self.file_tree.column('Filename', width=350)
                self.file_tree.column('Size (KB)', width=100, anchor='center')
                
                # Add scrollbar
                file_scrollbar = ttk.Scrollbar(file_list_frame, orient=tk.VERTICAL, command=self.file_tree.yview)
                self.file_tree.configure(yscrollcommand=file_scrollbar.set)
                
                self.file_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
                file_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
                
                # Bind selection event
                self.file_tree.bind('<<TreeviewSelect>>', self.on_file_select)
                
                # File info label
                self.file_info_label = ttk.Label(file_section, text="No file selected", font=('Arial', 9, 'italic'))
                self.file_info_label.pack(fill=tk.X, pady=(5, 0))
                
                # Column selection section
                self.column_section = ttk.LabelFrame(main_frame, text="Step 2: Select X and Y Axis Columns", padding="10")
                self.column_section.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
                
                # Initially disable column section
                self.column_section.state(['disabled'])
                
                # Create column selection frame
                col_selection_frame = ttk.Frame(self.column_section)
                col_selection_frame.pack(fill=tk.BOTH, expand=True)
                
                # X-axis selection
                x_frame = ttk.Frame(col_selection_frame)
                x_frame.pack(fill=tk.X, pady=(0, 15))
                
                ttk.Label(x_frame, text="X-Axis Column:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(0, 10))
                self.x_column_var = tk.StringVar()
                self.x_dropdown = ttk.Combobox(x_frame, textvariable=self.x_column_var, state='readonly', width=30)
                self.x_dropdown.pack(side=tk.LEFT, fill=tk.X, expand=True)
                self.x_dropdown.bind('<<ComboboxSelected>>', self.on_x_select)
                
                # X-axis info
                self.x_info_label = ttk.Label(x_frame, text="", font=('Arial', 8))
                self.x_info_label.pack(side=tk.LEFT, padx=(10, 0))
                
                # Y-axis selection
                y_frame = ttk.Frame(col_selection_frame)
                y_frame.pack(fill=tk.X, pady=(0, 15))
                
                ttk.Label(y_frame, text="Y-Axis Column:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(0, 10))
                self.y_column_var = tk.StringVar()
                self.y_dropdown = ttk.Combobox(y_frame, textvariable=self.y_column_var, state='readonly', width=30)
                self.y_dropdown.pack(side=tk.LEFT, fill=tk.X, expand=True)
                self.y_dropdown.bind('<<ComboboxSelected>>', self.on_y_select)
                
                # Y-axis info
                self.y_info_label = ttk.Label(y_frame, text="", font=('Arial', 8))
                self.y_info_label.pack(side=tk.LEFT, padx=(10, 0))
                
                # Data preview section
                preview_section = ttk.LabelFrame(main_frame, text="Data Preview", padding="10")
                preview_section.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
                
                # Preview text widget with scrollbar
                preview_frame = ttk.Frame(preview_section)
                preview_frame.pack(fill=tk.BOTH, expand=True)
                
                self.preview_text = tk.Text(preview_frame, height=8, wrap=tk.NONE, font=('Courier', 9))
                preview_scroll_y = ttk.Scrollbar(preview_frame, orient=tk.VERTICAL, command=self.preview_text.yview)
                preview_scroll_x = ttk.Scrollbar(preview_frame, orient=tk.HORIZONTAL, command=self.preview_text.xview)
                self.preview_text.configure(yscrollcommand=preview_scroll_y.set, xscrollcommand=preview_scroll_x.set)
                
                self.preview_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
                preview_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
                preview_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
                
                # Column info section
                info_section = ttk.LabelFrame(main_frame, text="Column Information", padding="10")
                info_section.pack(fill=tk.X, pady=(0, 10))
                
                self.column_info_text = tk.Text(info_section, height=4, wrap=tk.WORD, font=('Arial', 9))
                self.column_info_text.pack(fill=tk.BOTH, expand=True)
                
                # Button frame
                button_frame = ttk.Frame(main_frame)
                button_frame.pack(fill=tk.X)
                
                self.confirm_button = ttk.Button(button_frame, text="Confirm Selection", command=self.confirm_selection, state='disabled')
                self.confirm_button.pack(side=tk.RIGHT, padx=5)
                
                ttk.Button(button_frame, text="Refresh Files", command=self.refresh_files).pack(side=tk.RIGHT, padx=5)
                ttk.Button(button_frame, text="Cancel", command=self.master.destroy).pack(side=tk.RIGHT, padx=5)
                
                # Status bar
                self.status_bar = ttk.Label(self.master, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
                self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
            
            def populate_file_list(self):
                """Populate the file list treeview"""
                for item in self.file_tree.get_children():
                    self.file_tree.delete(item)
                
                for idx, (filename, path, size) in enumerate(self.csv_files, start=1):
                    self.file_tree.insert('', 'end', values=(idx, filename, f"{size:.1f}"), 
                                         tags=(path,))
            
            def on_file_select(self, event):
                """Handle file selection"""
                selection = self.file_tree.selection()
                if not selection:
                    return
                
                item = selection[0]
                file_path = self.file_tree.item(item, 'tags')[0]
                filename = self.file_tree.item(item, 'values')[1]
                
                try:
                    self.current_df = pd.read_csv(file_path)
                    self.selected_file_path = file_path
                    
                    rows, cols = self.current_df.shape
                    self.file_info_label.config(text=f"Selected: {filename} | Rows: {rows} | Columns: {cols}")
                    
                    columns = self.current_df.columns.tolist()
                    self.x_dropdown['values'] = columns
                    self.y_dropdown['values'] = columns
                    
                    self.x_column_var.set('')
                    self.y_column_var.set('')
                    self.x_info_label.config(text="")
                    self.y_info_label.config(text="")
                    
                    self.column_section.state(['!disabled'])
                    self.update_column_info()
                    self.update_preview()
                    
                    self.status_bar.config(text=f"Loaded: {filename} - {rows} rows, {cols} columns")
                    
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to load CSV file: {e}")
                    self.column_section.state(['disabled'])
                    self.file_info_label.config(text="Error loading file")
            
            def update_column_info(self):
                """Display information about columns"""
                if self.current_df is None:
                    return
                
                self.column_info_text.delete(1.0, tk.END)
                
                info_text = "Column Details:\n"
                info_text += "-" * 50 + "\n"
                
                for col in self.current_df.columns:
                    dtype = self.current_df[col].dtype
                    non_null = self.current_df[col].count()
                    unique = self.current_df[col].nunique()
                    
                    info_text += f"• {col}: {dtype} | Non-null: {non_null}/{len(self.current_df)} | Unique: {unique}\n"
                    
                    if pd.api.types.is_numeric_dtype(self.current_df[col]):
                        min_val = self.current_df[col].min()
                        max_val = self.current_df[col].max()
                        info_text += f"  Range: {min_val:.2f} - {max_val:.2f}\n"
                
                self.column_info_text.insert(1.0, info_text)
                self.column_info_text.config(state='disabled')
            
            def update_preview(self):
                """Update data preview"""
                if self.current_df is None:
                    return
                
                self.preview_text.delete(1.0, tk.END)
                preview_data = self.current_df.head(10).to_string(index=False)
                self.preview_text.insert(1.0, preview_data)
            
            def on_x_select(self, event):
                """Handle X-axis column selection"""
                self.selected_x_column = self.x_column_var.get()
                self.update_column_info_selection()
                self.update_preview_with_selection()
                self.check_confirm_button_state()
            
            def on_y_select(self, event):
                """Handle Y-axis column selection"""
                self.selected_y_column = self.y_column_var.get()
                self.update_column_info_selection()
                self.update_preview_with_selection()
                self.check_confirm_button_state()
            
            def update_column_info_selection(self):
                """Update column info with selection highlights"""
                self.column_info_text.config(state='normal')
                self.column_info_text.delete(1.0, tk.END)
                
                info_text = "Column Details:\n"
                info_text += "-" * 50 + "\n"
                
                for col in self.current_df.columns:
                    dtype = self.current_df[col].dtype
                    non_null = self.current_df[col].count()
                    unique = self.current_df[col].nunique()
                    
                    if col == self.selected_x_column:
                        prefix = "→ X-AXIS: "
                    elif col == self.selected_y_column:
                        prefix = "→ Y-AXIS: "
                    else:
                        prefix = "  "
                    
                    info_text += f"{prefix}{col}: {dtype} | Non-null: {non_null}/{len(self.current_df)} | Unique: {unique}\n"
                    
                    if pd.api.types.is_numeric_dtype(self.current_df[col]):
                        min_val = self.current_df[col].min()
                        max_val = self.current_df[col].max()
                        info_text += f"     Range: {min_val:.2f} - {max_val:.2f}\n"
                
                self.column_info_text.insert(1.0, info_text)
                self.column_info_text.config(state='disabled')
                
                if self.selected_x_column:
                    x_dtype = self.current_df[self.selected_x_column].dtype
                    self.x_info_label.config(text=f"({x_dtype})")
                else:
                    self.x_info_label.config(text="")
                
                if self.selected_y_column:
                    y_dtype = self.current_df[self.selected_y_column].dtype
                    self.y_info_label.config(text=f"({y_dtype})")
                else:
                    self.y_info_label.config(text="")
            
            def update_preview_with_selection(self):
                """Update preview to show selected columns only"""
                if self.current_df is None:
                    return
                
                self.preview_text.delete(1.0, tk.END)
                
                if self.selected_x_column and self.selected_y_column:
                    preview_data = self.current_df[[self.selected_x_column, self.selected_y_column]].head(10)
                    preview_text = preview_data.to_string(index=False)
                    self.preview_text.insert(1.0, preview_text)
                    
                    stats_text = f"\n\nStatistics:\nX ({self.selected_x_column}): {self.current_df[self.selected_x_column].describe()['mean']:.2f} (mean)\n"
                    stats_text += f"Y ({self.selected_y_column}): {self.current_df[self.selected_y_column].describe()['mean']:.2f} (mean)"
                    self.preview_text.insert(tk.END, stats_text)
                else:
                    preview_data = self.current_df.head(10).to_string(index=False)
                    self.preview_text.insert(1.0, preview_data)
            
            def check_confirm_button_state(self):
                """Enable confirm button only if both columns are selected"""
                if self.selected_x_column and self.selected_y_column and self.selected_x_column != self.selected_y_column:
                    self.confirm_button.config(state='normal')
                    self.status_bar.config(text=f"Ready to confirm: X='{self.selected_x_column}', Y='{self.selected_y_column}'")
                elif self.selected_x_column and self.selected_y_column and self.selected_x_column == self.selected_y_column:
                    self.status_bar.config(text="Error: X and Y columns must be different", foreground='red')
                    self.confirm_button.config(state='disabled')
                else:
                    self.confirm_button.config(state='disabled')
                    self.status_bar.config(text="Please select both X and Y axis columns", foreground='black')
            
            def confirm_selection(self):
                """Confirm the selection and close the GUI"""
                if self.selected_x_column and self.selected_y_column:
                    if self.selected_x_column != self.selected_y_column:
                        self.master.destroy()
                    else:
                        messagebox.showerror("Error", "X and Y columns must be different")
                else:
                    messagebox.showerror("Error", "Please select both X and Y columns")
            
            def refresh_files(self):
                """Refresh the list of CSV files"""
                try:
                    all_files = os.listdir(csv_dir)
                    new_csv_files = []
                    for f in all_files:
                        file_path = os.path.join(csv_dir, f)
                        if os.path.isfile(file_path) and f.lower().endswith('.csv'):
                            file_size = os.path.getsize(file_path) / 1024
                            new_csv_files.append((f, file_path, file_size))
                    
                    if new_csv_files:
                        self.csv_files = new_csv_files
                        self.populate_file_list()
                        self.status_bar.config(text=f"Refreshed: {len(new_csv_files)} CSV files found")
                    else:
                        messagebox.showwarning("No Files", "No CSV files found in directory")
                        
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to refresh: {e}")
        
        root = tk.Tk()
        app = CSVSelectorGUI(root, csv_files)
        
        root.update_idletasks()
        width = root.winfo_width()
        height = root.winfo_height()
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f'{width}x{height}+{x}+{y}')
        
        root.mainloop()
        
        if hasattr(app, 'selected_file_path') and app.selected_file_path and \
           hasattr(app, 'selected_x_column') and app.selected_x_column and \
           hasattr(app, 'selected_y_column') and app.selected_y_column:
            return app.selected_file_path, app.selected_x_column, app.selected_y_column
        else:
            return None, None, None
        
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None, None, None