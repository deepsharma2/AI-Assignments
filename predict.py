import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("mnist_cnn.h5")

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = cv2.resize(gray, (28,28))
    roi = roi.reshape(1,28,28,1) / 255.0
    pred = model.predict(roi, verbose=0)
    label = np.argmax(pred)

    cv2.putText(frame, f"Prediction: {label}", (50,50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)
    cv2.imshow("Webcam Prediction", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
