import tkinter as tk
from tkinter import ttk, messagebox
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def select_and_view_image():
    """
    Launches an interactive GUI for selecting and viewing images from 'output_dir'.
    Each selected image opens in an independent matplotlib viewer window.
    The main GUI remains active for selecting additional images.
    """
    # Define the subdirectory path
    image_dir = "output_dir"
    
    # Define supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}
    
    # Check if directory exists
    if not os.path.exists(image_dir):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Error", f"The directory '{image_dir}' does not exist.")
        return None
    
    if not os.path.isdir(image_dir):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Error", f"'{image_dir}' is not a directory.")
        return None
    
    # Get image files
    try:
        all_files = os.listdir(image_dir)
        image_files = []
        for f in all_files:
            file_path = os.path.join(image_dir, f)
            if os.path.isfile(file_path):
                file_ext = os.path.splitext(f)[1].lower()
                if file_ext in image_extensions:
                    file_size = os.path.getsize(file_path) / 1024
                    image_files.append((f, file_path, file_size))
        
        if not image_files:
            root = tk.Tk()
            root.withdraw()
            messagebox.showwarning("No Images", f"No image files found in '{image_dir}'\nSupported formats: {', '.join(image_extensions)}")
            return None
        
        # Create the main GUI window
        class ImageSelectorGUI:
            def __init__(self, master, images):
                self.master = master
                self.images = images
                self.selected_image_path = None
                self.setup_ui()
            
            def setup_ui(self):
                self.master.title("Image Selector")
                self.master.geometry("600x500")
                self.master.resizable(True, True)
                
                instructions_frame = ttk.Frame(self.master)
                instructions_frame.pack(fill=tk.X, padx=10, pady=5)
                
                instructions = ttk.Label(instructions_frame, 
                                        text="Select an image to view (each image opens in its own viewer window):",
                                        font=('Arial', 10, 'bold'))
                instructions.pack(pady=5)
                
                tree_frame = ttk.Frame(self.master)
                tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
                
                scrollbar = ttk.Scrollbar(tree_frame)
                scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
                
                columns = ('#', 'Filename', 'Size (KB)')
                self.tree = ttk.Treeview(tree_frame, columns=columns, show='headings', 
                                         yscrollcommand=scrollbar.set)
                
                self.tree.heading('#', text='#')
                self.tree.heading('Filename', text='Filename')
                self.tree.heading('Size (KB)', text='Size (KB)')
                
                self.tree.column('#', width=50, anchor='center')
                self.tree.column('Filename', width=350)
                self.tree.column('Size (KB)', width=100, anchor='center')
                
                for idx, (filename, path, size) in enumerate(self.images, start=1):
                    self.tree.insert('', 'end', values=(idx, filename, f"{size:.1f}"), tags=(path,))
                
                self.tree.pack(fill=tk.BOTH, expand=True)
                scrollbar.config(command=self.tree.yview)
                
                self.tree.bind('<Double-Button-1>', self.on_image_select)
                
                button_frame = ttk.Frame(self.master)
                button_frame.pack(fill=tk.X, padx=10, pady=10)
                
                select_btn = ttk.Button(button_frame, text="Open Selected Image", 
                                       command=self.open_selected_image)
                select_btn.pack(side=tk.LEFT, padx=5)
                
                refresh_btn = ttk.Button(button_frame, text="Refresh List", 
                                        command=self.refresh_list)
                refresh_btn.pack(side=tk.LEFT, padx=5)
                
                close_btn = ttk.Button(button_frame, text="Close", 
                                      command=self.master.destroy)
                close_btn.pack(side=tk.RIGHT, padx=5)
                
                self.status_bar = ttk.Label(self.master, text=f"Total images: {len(self.images)}", 
                                           relief=tk.SUNKEN, anchor=tk.W)
                self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
                
                self.tree.focus_set()
            
            def open_selected_image(self):
                selection = self.tree.selection()
                if not selection:
                    messagebox.showwarning("No Selection", "Please select an image first.")
                    return
                
                item = selection[0]
                image_path = self.tree.item(item, 'tags')[0]
                filename = self.tree.item(item, 'values')[1]
                self.open_image_viewer(image_path, filename)
            
            def on_image_select(self, event):
                self.open_selected_image()
            
            def open_image_viewer(self, image_path, filename):
                try:
                    pil_img = Image.open(image_path)
                    img_array = np.array(pil_img)
                    
                    fig, ax = plt.subplots(figsize=(12, 8))
                    ax.imshow(img_array)
                    ax.axis('off')
                    
                    img_size = f"{pil_img.width} x {pil_img.height}"
                    ax.set_title(f"{filename}\nSize: {img_size}", fontsize=10, pad=20)
                    
                    original_xlim = (0, img_array.shape[1])
                    original_ylim = (img_array.shape[0], 0)
                    
                    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
                    
                    def on_key(event):
                        if event.key == 'q':
                            plt.close(fig)
                        elif event.key == 'h' or event.key == 'home':
                            ax.set_xlim(original_xlim)
                            ax.set_ylim(original_ylim)
                            fig.canvas.draw()
                    
                    def on_scroll(event):
                        xlim = ax.get_xlim()
                        ylim = ax.get_ylim()
                        x_range = xlim[1] - xlim[0]
                        y_range = ylim[1] - ylim[0]
                        
                        if event.inaxes == ax:
                            xdata, ydata = event.xdata, event.ydata
                        else:
                            xdata, ydata = (xlim[0] + x_range/2), (ylim[0] + y_range/2)
                        
                        if event.button == 'up':
                            scale_factor = 0.9
                        else:
                            scale_factor = 1.1
                        
                        new_x_range = x_range * scale_factor
                        new_y_range = y_range * scale_factor
                        
                        new_xlim = (xdata - new_x_range/2, xdata + new_x_range/2)
                        new_ylim = (ydata - new_y_range/2, ydata + new_y_range/2)
                        
                        ax.set_xlim(new_xlim)
                        ax.set_ylim(new_ylim)
                        
                        if hasattr(fig.canvas, 'toolbar') and fig.canvas.toolbar:
                            fig.canvas.toolbar.push_current()
                        fig.canvas.draw()
                    
                    fig.canvas.mpl_connect('key_press_event', on_key)
                    fig.canvas.mpl_connect('scroll_event', on_scroll)
                    
                    print("\n" + "="*50)
                    print(f"Viewing: {filename}")
                    print("CONTROLS:")
                    print("-"*50)
                    print("  LEFT CLICK + DRAG  → Pan")
                    print("  SCROLL WHEEL       → Zoom (reduced sensitivity)")
                    print("  RIGHT CLICK + DRAG → Zoom to rectangle")
                    print("  HOME or 'h'        → Reset view")
                    print("  'q'                → Close this viewer")
                    print("="*50 + "\n")
                    
                    plt.show()
                    
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to open image: {e}")
            
            def refresh_list(self):
                for item in self.tree.get_children():
                    self.tree.delete(item)
                
                try:
                    all_files = os.listdir(image_dir)
                    new_images = []
                    for f in all_files:
                        file_path = os.path.join(image_dir, f)
                        if os.path.isfile(file_path):
                            file_ext = os.path.splitext(f)[1].lower()
                            if file_ext in image_extensions:
                                file_size = os.path.getsize(file_path) / 1024
                                new_images.append((f, file_path, file_size))
                    
                    for idx, (filename, path, size) in enumerate(new_images, start=1):
                        self.tree.insert('', 'end', values=(idx, filename, f"{size:.1f}"), tags=(path,))
                    
                    self.status_bar.config(text=f"Total images: {len(new_images)} (refreshed)")
                    self.images = new_images
                    
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to refresh: {e}")
        
        root = tk.Tk()
        app = ImageSelectorGUI(root, image_files)
        
        root.update_idletasks()
        width = root.winfo_width()
        height = root.winfo_height()
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f'{width}x{height}+{x}+{y}')
        
        root.mainloop()
        
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None

def launch_viewer():
    select_and_view_image()

if __name__ == "__main__":
    launch_viewer()