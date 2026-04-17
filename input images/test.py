from tensorflow.keras.models import load_model
import cv2
model = load_model('./eyedisease.h5')
image = cv2.imread('./3.jpg')
image = cv2.resize(image,(224,224))
image = image.reshape(-1,224,224,3)
pred = model.predict(image)
pred = pred[0][0]*100
print(pred)
if pred>80:
    print("Contract")
else:
    print("Normal")
