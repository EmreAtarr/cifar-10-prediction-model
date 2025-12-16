import os
import sys

import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Eğitilmiş modeli yükle
# exe çalışırken model dosyasını bulmak için
if getattr(sys, 'frozen', False):
    # exe'den çalışıyorsa
    application_path = os.path.dirname(sys.executable)
else:
    # normal python çalıştırması
    application_path = os.path.dirname(__file__)

model_path = os.path.join(application_path, "cnn_cifar10_model.h5")
model = load_model(model_path)
class_labels = ["Airplane","Automobile","Bird","Cat","Deer","Dog","Frog","Horse","Ship","Truck"]

# Tkinter pencere oluştur
root = tk.Tk()
root.title("CIFAR-10 Prediction")
root.configure(bg="#2b2b2b")  # koyu gri tema
root.geometry("900x500")

# Sol panel: tahmin edilebilecek objeler
left_frame = tk.Frame(root, bg="#2b2b2b", width=250)
left_frame.pack(side="left", fill="y", padx=10, pady=10)

left_title = tk.Label(left_frame, text="Predictable Objects", font=("Arial", 14, "bold"), bg="#2b2b2b", fg="white")
left_title.pack(pady=10)

for obj in class_labels:
    lbl = tk.Label(left_frame, text=obj, font=("Arial", 12), bg="#2b2b2b", fg="white")
    lbl.pack(anchor="w", padx=10)

# Orta panel: resim
center_frame = tk.Frame(root, bg="#2b2b2b")
center_frame.pack(side="left", fill="both", expand=True)

img_label = tk.Label(center_frame, bg="#2b2b2b")
img_label.pack(expand=True)

# Sağ panel: tahmin sonucu (chat kutusu tarzı)
right_frame = tk.Frame(root, bg="#1e1e1e", width=300)
right_frame.pack(side="right", fill="y", padx=10, pady=10)

right_title = tk.Label(right_frame, text="Prediction", font=("Arial", 14, "bold"), bg="#1e1e1e", fg="white")
right_title.pack(pady=10)

# Tahmin kutusu
result_box = tk.Text(right_frame, font=("Arial", 12), bg="#1e1e1e", fg="white", height=20, width=30, bd=0, highlightthickness=0)
result_box.pack(padx=5, pady=5)
result_box.insert(tk.END, "Select an image to predict...\n")
result_box.config(state="disabled")

# Hover efekti fonksiyonu
def on_enter(e):
    e.widget['bg'] = "#5a5f63"

def on_leave(e):
    e.widget['bg'] = "#3c3f41"

# Resim seçme ve tahmin fonksiyonu
def select_image():
    path = filedialog.askopenfilename()
    if path:
        # Resim gösterimi
        img = Image.open(path).resize((300,300))
        img_tk = ImageTk.PhotoImage(img)
        img_label.config(image=img_tk)
        img_label.image = img_tk

        # Model için hazırlık
        img_array = img.resize((32,32))
        img_array = image.img_to_array(img_array)/255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Tahmin
        pred = model.predict(img_array)
        class_index = np.argmax(pred)

        # Fade-in efekti simülasyonu: metni temizle ve ekle
        result_box.config(state="normal")
        result_box.delete("1.0", tk.END)
        text = f"Prediction:\n{class_labels[class_index]}"
        for i in range(len(text)):
            result_box.insert(tk.END, text[i])
            result_box.update()
            result_box.after(10)  # karakter karakter görünüm
        result_box.config(state="disabled")

# Buton
btn = tk.Button(center_frame, text="Select Image & Predict", command=select_image, font=("Arial", 12), bg="#3c3f41", fg="white", bd=0, padx=10, pady=5)
btn.pack(pady=10)
btn.bind("<Enter>", on_enter)
btn.bind("<Leave>", on_leave)

# Responsive düzen için pack_propagate kapat
left_frame.pack_propagate(False)
right_frame.pack_propagate(False)
center_frame.pack_propagate(False)

root.mainloop()
