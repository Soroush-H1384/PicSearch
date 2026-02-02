import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import os
import DSP



class ImageSearchApp:
    # --- CONSTANTS & THEME ---
    BG_COLOR = "#1e1e1e"        
    SIDEBAR_COLOR = "#252526"   
    TEXT_COLOR = "#d4d4d4"      
    SUBTEXT_COLOR = "#9d9d9d"   
    ACCENT_COLOR = "#007acc"    
    BORDER_COLOR = "#3e3e42"

    # difault = 1, 1 mean light mode and -1 mean dark mode
    MODE = 1
    def __init__(self, root):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config = os.path.join(current_dir,"config.txt")
        annoy_file = os.path.join(current_dir,"annoyDB.ann")
        self.projection_file = os.path.join(current_dir,"projection.npy")

        builder = DSP.MonkEyeBuilder()
        self.monkEye = builder\
                .set_model()\
                .set_database(config)\
                .set_number_tree(50)\
                .set_number_vector(512)\
                .set_annoy_index("angular")\
                .set_annoy_file(annoy_file)\
                .build()
        
        self.hash_tables = [DSP.Hash_table(256) for _ in range(10)]
        self.table = DSP.Table()
        self.annoy_tree = DSP.annoy_tree(10,512)

        self.projections = []
        self.similarity_images = []
        self.fig = None

        self.all_view = []

        for hash_table in self.hash_tables:
            self.projections.append(hash_table.projections)
            self.monkEye.remind(hash_table)

        self.monkEye.remind(self.table)

        self.monkEye.remind(self.annoy_tree)
        self.annoy_tree.building()
        


        self.root = root
        self.root.title("CBIR System - Content Based Image Retrieval")
        self.root.state("zoomed")
        self.root.configure(bg=self.BG_COLOR)

        
        # Variables
        self.selected_image_path = tk.StringVar(value="No file selected")
        self.searching_method = tk.IntVar(value=1)
        self.number_of_image = tk.IntVar(value=9)
        self.query_vector = None
        self.query_img_display = None

        # Setup Styles & UI
        self.setup_styles()
        self.create_layout()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')

        style.configure("TFrame", background=self.BG_COLOR)
        style.configure("Sidebar.TFrame", background=self.SIDEBAR_COLOR)
        style.configure("TLabel", background=self.BG_COLOR, foreground=self.TEXT_COLOR, font=("Segoe UI", 10))
        style.configure("Sidebar.TLabel", background=self.SIDEBAR_COLOR, foreground=self.TEXT_COLOR)
        style.configure("Header.TLabel", background=self.SIDEBAR_COLOR, foreground=self.ACCENT_COLOR, font=("Segoe UI", 14, "bold"))
        style.configure("Status.TLabel", background=self.SIDEBAR_COLOR, foreground="#4caf50", font=("Consolas", 9))
        style.configure("TLabelframe", background=self.SIDEBAR_COLOR, bordercolor=self.BORDER_COLOR)
        style.configure("TLabelframe.Label", background=self.SIDEBAR_COLOR, foreground=self.ACCENT_COLOR, font=("Segoe UI", 11, "bold"))
        style.configure("TRadiobutton", background=self.SIDEBAR_COLOR, foreground=self.TEXT_COLOR, font=("Segoe UI", 10))
        style.configure("TSeparator", background=self.BORDER_COLOR)
        style.configure("Vertical.TScrollbar", gripcount=0, background=self.SIDEBAR_COLOR, darkcolor=self.SIDEBAR_COLOR, lightcolor=self.SIDEBAR_COLOR, troughcolor=self.SIDEBAR_COLOR, bordercolor=self.SIDEBAR_COLOR, arrowcolor=self.TEXT_COLOR)
        style.configure("TButton", 
                        background=self.ACCENT_COLOR, 
                        foreground="white", 
                        borderwidth=0, 
                        font=("Segoe UI", 10, "bold"),
                        padding=6)
        
        style.map("TRadiobutton", background=[("active", self.SIDEBAR_COLOR)])
        style.map("TButton", 
                  background=[("active", "#005f9e")], 
                  relief=[("pressed", "sunken")])

    def create_layout(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill="both", expand=True)
        self.all_view.append(main_frame)

        # --- LEFT SIDEBAR CONTAINER (For Scrolling) ---
        sidebar_container = ttk.Frame(main_frame, style="Sidebar.TFrame", width=340)
        sidebar_container.pack(side="left", fill="y")
        self.all_view.append(sidebar_container)

        sidebar_container.pack_propagate(False)

        # Canvas for sidebar
        self.sidebar_canvas = tk.Canvas(sidebar_container, bg=self.SIDEBAR_COLOR, highlightthickness=0)
        sidebar_scrollbar = ttk.Scrollbar(sidebar_container, orient="vertical", command=self.sidebar_canvas.yview, style="Vertical.TScrollbar")
        
        # The actual frame inside the canvas
        self.sidebar = ttk.Frame(self.sidebar_canvas, style="Sidebar.TFrame", padding=15)
        self.sidebar.bind("<Configure>", lambda e: self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all")))
        
        # Create window inside canvas
        self.sidebar_canvas.create_window((0, 0), window=self.sidebar, anchor="nw", width=320)
        self.sidebar_canvas.configure(yscrollcommand=sidebar_scrollbar.set)
        self.sidebar_canvas.pack(side="left", fill="both", expand=True)
        self.all_view.append(self.sidebar_canvas)
        sidebar_scrollbar.pack(side="right", fill="y")
        self.all_view.append(sidebar_scrollbar)



        # Bind mousewheel specifically to sidebar (to avoid conflict with results)
        def _on_mousewheel(event):
            self.sidebar_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        # Bind only when mouse enters sidebar
        self.sidebar_canvas.bind("<Enter>", lambda e: self.sidebar_canvas.bind_all("<MouseWheel>", _on_mousewheel))
        self.sidebar_canvas.bind("<Leave>", lambda e: self.sidebar_canvas.unbind_all("<MouseWheel>"))

        # --- SIDEBAR CONTENT ---
        ttk.Label(self.sidebar, text="SETTINGS", style="Header.TLabel").pack(anchor="w", pady=(0, 10))

        # Input Group
        input_group = ttk.LabelFrame(self.sidebar, text=" INPUT IMAGE ", padding=10)
        input_group.pack(fill="x", pady=10)
        self.all_view.append(input_group)


        self.btn_browse = ttk.Button(input_group, text="📂 Upload Image", command=self.select_image, cursor="hand2")
        self.btn_browse.pack(fill="x", pady=5)
        self.all_view.append(self.btn_browse)

        
        self.lbl_path = ttk.Label(input_group, textvariable=self.selected_image_path, wraplength=280, foreground=self.SUBTEXT_COLOR, font=("Consolas", 8), style="Sidebar.TLabel")
        self.lbl_path.pack(fill="x", pady=5)
        self.all_view.append(self.lbl_path)


        # PREVIEW LABEL
        self.lbl_query_preview = tk.Label(input_group, text="[No Image Selected]", bg=self.SIDEBAR_COLOR, fg=self.SUBTEXT_COLOR, pady=20)
        self.lbl_query_preview.pack(fill="both", expand=True, pady=5)
        self.all_view.append(self.lbl_query_preview)


        # Settings Group
        settings_group = ttk.LabelFrame(self.sidebar, text=" ALGORITHMS ", padding=15)
        settings_group.pack(fill="x", pady=15)
        self.all_view.append(settings_group)


        ttk.Radiobutton(settings_group, text="LSH (Hash - Fast)", variable=self.searching_method, value=1).pack(anchor="w", pady=5)
        ttk.Radiobutton(settings_group, text="Brute Force (Exact)", variable=self.searching_method, value=2).pack(anchor="w", pady=5)
        ttk.Radiobutton(settings_group, text="Annoy Tree", variable=self.searching_method, value=3).pack(anchor="w", pady=5)

        ttk.Separator(settings_group, orient="horizontal").pack(fill="x", pady=10)
        
        ttk.Label(settings_group, text="Top K Results:", style="Sidebar.TLabel").pack(anchor="w")
        
        self.scale_num = tk.Scale(settings_group, from_=1, to=50, orient="horizontal", 
                                  variable=self.number_of_image, 
                                  bg=self.SIDEBAR_COLOR, fg=self.TEXT_COLOR, 
                                  troughcolor=self.BG_COLOR, highlightthickness=0, activebackground=self.ACCENT_COLOR)
        self.scale_num.pack(fill="x", pady=5)
        self.all_view.append(self.scale_num)


        self.btn_search = ttk.Button(self.sidebar, text="🔍 START SEARCH", command=self.show_similarity_image, cursor="hand2")
        self.btn_search.pack(fill="x", pady=20, ipady=5)
        self.all_view.append(self.btn_search)


        self.dark_mode = tk.Button(self.sidebar,text="dark mode",command= self.change_mode)
        self.dark_mode.pack(fill="x", pady=20, ipady=5)
        self.all_view.append(self.dark_mode)


        self.manage_database = ttk.Button(self.sidebar, text="Manage Database",command=self.open_popup)
        self.manage_database.pack(fill="x",pady=20, ipady=5)



        self.lbl_status = ttk.Label(self.sidebar, text="System Ready", style="Status.TLabel")
        self.lbl_status.pack(side="bottom", anchor="w", pady=(20, 0))
        self.all_view.append(self.lbl_status)


        # --- RIGHT PANEL (Results) ---
        right_panel = ttk.Frame(main_frame, padding=15)
        right_panel.pack(side="right", fill="both", expand=True)
        self.all_view.append(right_panel)


        results_label = ttk.Label(right_panel, text="Search Results", font=("Segoe UI", 14, "bold"))
        results_label.pack(anchor="w", pady=(0, 10))
        self.all_view.append(results_label)


        results_frame_container = tk.Frame(right_panel, bg=self.BG_COLOR, highlightbackground=self.BORDER_COLOR, highlightthickness=1)
        results_frame_container.pack(side="top", fill="both", expand=True, pady=(0, 15))
        self.all_view.append(results_frame_container)


        self.canvas_results = tk.Canvas(results_frame_container, background=self.BG_COLOR, highlightthickness=0)
        scrollbar_res = ttk.Scrollbar(results_frame_container, orient="vertical", command=self.canvas_results.yview, style="Vertical.TScrollbar")
        
        self.scrollable_frame = tk.Frame(self.canvas_results, bg=self.BG_COLOR)
        
        self.scrollable_frame.bind("<Configure>", lambda e: self.canvas_results.configure(scrollregion=self.canvas_results.bbox("all")))
        self.canvas_results.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas_results.configure(yscrollcommand=scrollbar_res.set)

        self.canvas_results.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scrollbar_res.pack(side="right", fill="y")
        self.all_view.append(scrollbar_res)

        
        # Chart Frame - Fixed Height
        self.chart_frame = tk.LabelFrame(right_panel, text=" Vector Space Analysis ", bg=self.BG_COLOR, fg=self.SUBTEXT_COLOR, padx=5, pady=5, height=300)
        self.chart_frame.pack(side="bottom", fill="x")
        self.all_view.append(self.chart_frame)
        self.chart_frame.pack_propagate(False)

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            self.selected_image_path.set(file_path)
            self.load_preview(file_path)
            
            try:
                self.lbl_status.config(text="Generating embedding...", foreground="#e6a23c")
                # self.root.update_idletasks()
                self.query_vector = self.monkEye.embedder(file_path)
                self.lbl_status.config(text="Embedding Ready.", foreground="#4caf50")
            except Exception as e:
                self.lbl_status.config(text=f"Error: {str(e)}", foreground="#f44336")

    def load_preview(self, path):
        try:
            img = Image.open(path)
            # Optimized for sidebar width (280px)
            aspect_ratio = img.width / img.height
            new_width = 280 
            
            # Avoid division by zero
            if aspect_ratio == 0: aspect_ratio = 1

            new_height = int(new_width / aspect_ratio)
            
            # If extremely tall, limit height
            if new_height > 400:
                new_height = 400
                new_width = int(new_height * aspect_ratio)

            img = img.resize((new_width, new_height), Image.LANCZOS)
            self.query_img_display = ImageTk.PhotoImage(img)
            
            self.lbl_query_preview.config(image=self.query_img_display, text="", pady=0)
            
            # Update scrollregion
            self.sidebar.update_idletasks()
            self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

        except Exception as e:
            print(f"Preview Error: {e}")
            self.lbl_query_preview.config(text="Preview Error")

    def open_popup(self):
        popup = tk.Toplevel(root)
        popup.title("Popup Window")
        popup.geometry("300x150")

        popup.grab_set()
        self.image_path = tk.StringVar()
        self.img_name = tk.StringVar()
        self.image_name = tk.Entry(popup,textvariable=self.img_name)
        self.image_name.pack()
        
        btn_choose = tk.Button(popup, text="Choose", command=self.select_img)
        btn_choose.pack()
        btn_close = tk.Button(popup, text="Add", command=self.add_img_ds)
        btn_close.pack()
        btn_close = tk.Button(popup, text="Close", command=popup.destroy)
        btn_close.pack()

    def select_img(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            self.image_path.set(file_path)
            self.img_name.set(os.path.splitext(os.path.basename(file_path))[0])

    def add_img_ds(self):
        if self.image_path:
            vector = self.monkEye.embedder(self.image_path.get())
            self.monkEye._database.insert(self.img_name.get(),self.image_path.get(),vector)
            self.image_name.delete(0,tk.END)
            self.image_path.set("")

    def show_similarity_image(self):
        
        # 2. Check if image selected
        if self.query_vector is None:
            messagebox.showwarning("Warning", "Please select an image first.")
            return

        k = self.number_of_image.get()
        
        # 3. Clear previous results
        for widget in self.scrollable_frame.winfo_children(): widget.destroy()
        for widget in self.chart_frame.winfo_children(): widget.destroy()

        self.lbl_status.config(text="Searching...", foreground="#e6a23c")
        self.root.update_idletasks()

        # 4. Perform Search
        try:
            results = sorted(set(self.search()), key = lambda x: x[1], reverse= True)[0:k]
        except Exception as e:
            messagebox.showerror("Search Error", str(e))
            self.lbl_status.config(text="Search Failed", foreground="#f44336")
            return

        if not results:
            self.lbl_status.config(text="No results found.", foreground="#f44336")
            return

        # 5. Display
        self.display_images(results)
        self.fig = self.monkEye.create_chart(results)
        self.plot_distances(results)
        self.lbl_status.config(text=f"Found {len(results)} images.", foreground="#4caf50")

    def search(self):
        if self.selected_image_path.get():
            if self.searching_method.get() == 1:
                vector = self.monkEye.embedder(self.selected_image_path.get())
                condidates = []
                for hash_table in self.hash_tables:
                    condidates += hash_table.search_image(vector)
                return condidates
            elif self.searching_method.get() == 2:
                vector = self.monkEye.embedder(self.selected_image_path.get())
                condidate = self.table.search_image(vector)
                return condidate
            elif self.searching_method.get() == 3:
                vector = self.monkEye.embedder(self.selected_image_path.get())
                condidate = self.annoy_tree.search_image(vector,self.number_of_image.get())
                return condidate
        else:
            self.throwError("select an image or enter an url")

    def change_mode(self):
        self.MODE *= -1
        if self.MODE == -1 :
            self.BG_COLOR = "#1e1e1e"        
            self.SIDEBAR_COLOR = "#252526"   
            self.TEXT_COLOR = "#d4d4d4"      
            self.SUBTEXT_COLOR = "#9d9d9d"   
            self.ACCENT_COLOR = "#007acc"    
            self.BORDER_COLOR = "#3e3e42"
        else:
            self.BG_COLOR       = "#ffffff"  
            self.SIDEBAR_COLOR  = "#f3f3f3"   
            self.TEXT_COLOR     = "#1e1e1e"   
            self.SUBTEXT_COLOR  = "#4d4d4d"   
            self.ACCENT_COLOR   = "#0066cc"  
            self.BORDER_COLOR   = "#d0d0d0" 

    def update_theme(self):
        for veiw in self.all_view:
            pass

    def display_images(self, results):
        row, col = 0, 0
        max_cols = 5 

        for img_id, dist in results:
            path = self.monkEye._database.getUrl(img_id)
            # Create card frame
            card = tk.Frame(self.scrollable_frame, bg=self.SIDEBAR_COLOR, padx=5, pady=5, highlightbackground=self.BORDER_COLOR, highlightthickness=1)
            card.grid(row=row, column=col, padx=10, pady=10, sticky="nsew")

            if path and os.path.exists(path):
                try:
                    img = Image.open(path)
                    img.thumbnail((180, 180))
                    photo = ImageTk.PhotoImage(img)
                    lbl_img = tk.Label(card, image=photo, bg=self.SIDEBAR_COLOR)
                    lbl_img.image = photo 
                    lbl_img.pack()
                except: pass
            else:
                 tk.Label(card, text="[Image Not Found\nor Mock Mode]", bg=self.SIDEBAR_COLOR, fg=self.SUBTEXT_COLOR).pack(pady=20)

            lbl_info = tk.Label(card, text=f"ID: {img_id}\nDist: {dist:.2f}", 
                                bg=self.SIDEBAR_COLOR, fg=self.TEXT_COLOR, font=("Consolas", 9), justify="center")
            lbl_info.pack(pady=5)

            col += 1
            if col >= max_cols:
                col = 0
                row += 1

    def style_dark_plot(self, fig, ax):
        fig.patch.set_facecolor(self.BG_COLOR)
        ax.set_facecolor(self.SIDEBAR_COLOR)
        ax.spines['bottom'].set_color(self.TEXT_COLOR)
        ax.spines['top'].set_color(self.BORDER_COLOR) 
        ax.spines['left'].set_color(self.TEXT_COLOR)
        ax.spines['right'].set_color(self.BORDER_COLOR)
        ax.tick_params(axis='x', colors=self.TEXT_COLOR)
        ax.tick_params(axis='y', colors=self.TEXT_COLOR)
        ax.yaxis.label.set_color(self.TEXT_COLOR)
        ax.xaxis.label.set_color(self.TEXT_COLOR)
        ax.title.set_color(self.TEXT_COLOR)

    def plot_distances(self, results):
        # Clean up old plots to prevent memory leak
        plt.close('all')

        ids = [str(r[0]) for r in results]
        distances = [r[1] for r in results]

        fig, ax = plt.subplots(figsize=(8, 3), dpi=100)
        self.style_dark_plot(fig, ax)

        bars = ax.bar(ids, distances, color=self.ACCENT_COLOR, alpha=0.8)
        
        ax.set_ylabel("Distance")
        ax.set_ylim(0,1)
        ax.set_title("Result Similarities")
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.tight_layout()

        self.canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageSearchApp(root)
    root.mainloop()
