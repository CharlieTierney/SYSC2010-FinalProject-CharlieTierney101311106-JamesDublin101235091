import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import sys
import os

class MainMenu:
    def __init__(self, root):
        self.root = root
        self.root.title("Signal Processing Suite - Main Menu")
        self.root.geometry("500x400")
        self.root.resizable(False, False)
        
        # Store subprocesses
        self.processes = []
        
        self.setup_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="Signal Processing Suite", 
                font=('Arial', 16, 'bold')).pack(pady=(0, 20))
        
        ttk.Label(main_frame, text="Select an analysis tool to launch.\nMultiple tools can run simultaneously.",
                 font=('Arial', 10), justify='center').pack(pady=(0, 20))
        
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(button_frame, text="ECG/EMG Signal Processing", 
                  command=self.launch_ecg_gui, width=30).pack(pady=10)
        
        ttk.Button(button_frame, text="Generic Signal Processing", 
                  command=self.launch_misc_gui, width=30).pack(pady=10)
        
        ttk.Button(button_frame, text="Multi-Image Viewer", 
                  command=self.launch_image_viewer, width=30).pack(pady=10)
        
        ttk.Separator(button_frame, orient='horizontal').pack(fill=tk.X, pady=20)
        
        ttk.Button(button_frame, text="QUIT - Close All Applications", 
                  command=self.on_closing, width=30).pack(pady=10)
        
        self.status_bar = ttk.Label(self.root, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.active_label = ttk.Label(self.root, text="Active GUIs: 0", 
                                      font=('Arial', 8), foreground='gray')
        self.active_label.pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 2))
        
    def launch_ecg_gui(self):
        try:
            # Get the directory of the current script
            script_dir = os.path.dirname(os.path.abspath(__file__))
            ecg_path = os.path.join(script_dir, 'ecg_processing.py')
            
            if not os.path.exists(ecg_path):
                messagebox.showerror("Error", f"ECG processing module not found at:\n{ecg_path}")
                return
                
            process = subprocess.Popen([sys.executable, ecg_path])
            self.processes.append(process)
            self.update_status(f"ECG/EMG GUI launched (PID: {process.pid})")
            self.update_active_count()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch ECG GUI: {str(e)}")
            
    def launch_misc_gui(self):
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            misc_path = os.path.join(script_dir, 'misc_main.py')
            
            if not os.path.exists(misc_path):
                messagebox.showerror("Error", f"Generic signal module not found at:\n{misc_path}")
                return
                
            process = subprocess.Popen([sys.executable, misc_path])
            self.processes.append(process)
            self.update_status(f"Generic Signal GUI launched (PID: {process.pid})")
            self.update_active_count()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch Generic GUI: {str(e)}")
            
    def launch_image_viewer(self):
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            viewer_path = os.path.join(script_dir, 'image_viewer.py')
            
            if not os.path.exists(viewer_path):
                messagebox.showerror("Error", f"Image viewer module not found at:\n{viewer_path}")
                return
                
            process = subprocess.Popen([sys.executable, viewer_path])
            self.processes.append(process)
            self.update_status(f"Image Viewer launched (PID: {process.pid})")
            self.update_active_count()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch Image Viewer: {str(e)}")
            
    def update_status(self, message):
        self.status_bar.config(text=message)
        self.root.after(3000, lambda: self.status_bar.config(text="Ready"))
        
    def update_active_count(self):
        self.processes = [p for p in self.processes if p.poll() is None]
        self.active_label.config(text=f"Active GUIs: {len(self.processes)}")
        self.root.after(1000, self.update_active_count)
        
    def kill_all_processes(self):
        for process in self.processes:
            if process.poll() is None:
                try:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                except:
                    pass
        self.processes.clear()
        
    def on_closing(self):
        if self.processes:
            result = messagebox.askyesno("Confirm Exit", 
                                        f"There are {len(self.processes)} active GUI(s).\n"
                                        "Do you want to close all applications and exit?")
            if result:
                self.kill_all_processes()
                self.root.destroy()
        else:
            self.root.destroy()

def main():
    root = tk.Tk()
    app = MainMenu(root)
    
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    main()