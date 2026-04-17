from tkinter import *
import os
from PIL import ImageTk, Image
import tkinter.messagebox as tkMessageBox
from tkinter.filedialog import askopenfilename
import cv2
import matplotlib.pyplot as plt
import numpy as np


file = ''
l1 = None


home = Tk()
home.title("Retinal disease detection")
home.geometry("1240x900")
home.eval('tk::PlaceWindow . center')
home.resizable(0, 0)


bg_img = ImageTk.PhotoImage(Image.open("images/home.png"))
panel = Label(home, image=bg_img)
panel.place(x=0, y=0, relwidth=1, relheight=1)
panel.lower()  # keep background behind


def Exit():
    result = tkMessageBox.askquestion(
        "Retinal disease detection",
        'Are you sure you want to exit?',
        icon="warning"
    )
    if result == 'yes':
        home.destroy()


def browse():
    global file, l1
    if l1:
        l1.destroy()

    file = askopenfilename(
        initialdir=os.getcwd(),
        title="Select Image",
        filetypes=(("images", "*.png"), ("images", "*.jpg"), ("images", "*.jpeg"))
    )


def predict_model(model_path, disease_name):
    global file, l1

    if not file:
        tkMessageBox.showerror("Error", "Please select an image first")
        return

    try:
        # import inside to avoid crash at startup
        from tensorflow.keras.models import load_model

        model = load_model(model_path)

        image = cv2.imread(file)

        if image is None:
            tkMessageBox.showerror("Error", "Invalid image file")
            return

        img_display = image.copy()

        image = cv2.resize(image, (224, 224))
        image = image / 255.0
        image = image.reshape(-1, 224, 224, 3)

        pred = model.predict(image)
        v = pred.argmax()
        confidence = pred[0][v] * 100

        predt = disease_name if v == 0 else "other"
        acc = f" ({round(confidence, 2)}%)"

        if l1:
            l1.destroy()

        l1 = Label(
            home,
            text="Predicted Output Is: " + predt + acc,
            font=('', 14, 'bold'),
            bg="#343434",
            fg="#dcb86f"
        )
        l1.place(x=700, y=50)

        plt.imshow(cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB))
        plt.title(f"{disease_name}: {predt}{acc}")
        plt.axis('off')
        plt.show()

    except Exception as e:
        tkMessageBox.showerror("Error", str(e))


def predictc():
    predict_model('model/resnet_cataract.h5', "Cataract")

def predictg():
    predict_model('model/resnet_glaucoma.h5', "Glaucoma")

def predicth():
    predict_model('model/resnet_hypertension.h5', "Hypertension")

def predictm():
    predict_model('model/resnet_myopia.h5', "Myopia")

def predictd():
    predict_model('model/resnet_diabetes.h5', "Diabetes")


def about():
    about_win = Toplevel()
    about_win.title("Retinal disease detection")

    img = ImageTk.PhotoImage(Image.open("images/about.png"))
    panel = Label(about_win, image=img)
    panel.image = img
    panel.pack(fill="both", expand=True)

    about_win.geometry("1240x900")
    about_win.eval('tk::PlaceWindow . center')
    about_win.resizable(0, 0)


print("Buttons creating...")

img2 = ImageTk.PhotoImage(Image.open("images/1.png"))
b1 = Button(home, bd=0, image=img2, activebackground="#343434", command=browse)
b1.image = img2
b1.place(x=0, y=200)

img3 = ImageTk.PhotoImage(Image.open("images/2.png"))
b2 = Button(home, bd=0, image=img3, activebackground="#343434", command=predictc)
b2.image = img3
b2.place(x=0, y=290)

img6 = ImageTk.PhotoImage(Image.open("images/5.png"))
b5 = Button(home, bd=0, image=img6, activebackground="#343434", command=predictm)
b5.image = img6
b5.place(x=0, y=543)

img4 = ImageTk.PhotoImage(Image.open("images/3.png"))
b3 = Button(home, bd=0, image=img4, activebackground="#343434", command=predictg)
b3.image = img4
b3.place(x=0, y=373)

img5 = ImageTk.PhotoImage(Image.open("images/4.png"))
b4 = Button(home, bd=0, image=img5, activebackground="#343434", command=predicth)
b4.image = img5
b4.place(x=0, y=460)

img7 = ImageTk.PhotoImage(Image.open("images/6.png"))
b6 = Button(home, bd=0, image=img7, activebackground="#343434", command=predictd)
b6.image = img7
b6.place(x=0, y=630)

img8 = ImageTk.PhotoImage(Image.open("images/7.png"))
b7 = Button(home, bd=0, image=img8, activebackground="#343434", command=about)
b7.image = img8
b7.place(x=76, y=795)

img9 = ImageTk.PhotoImage(Image.open("images/8.png"))
b8 = Button(home, bd=0, image=img9, activebackground="#343434", command=Exit)
b8.image = img9
b8.place(x=752, y=785)

home.mainloop()