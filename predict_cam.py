import cv2
import numpy as np
import tensorflow as tf

# Load trained model
# Ensure this model path is correct
model = tf.keras.models.load_model("hand_gesture_model.h5") 
# Replace with the 10 actual gesture names from the Leap Motion dataset (01_palm, 02_l, etc.)
class_labels = ['01_palm', '02_l', '03_fist', '04_fist_moved', '05_thumb', 
                '06_index', '07_ok', '08_palm_moved', '09_c', '10_down'] 

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Convert to Grayscale (Crucial step for Leap Motion dataset compatibility)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Preprocess frame for prediction
    # Resize to the model's input size (64x64)
    img = cv2.resize(gray_frame, (64, 64)) 
    
    # Normalize the pixel values
    img = img / 255.0
    
    # Expand dimensions to match the expected input shape: (1, 64, 64, 1)
    # The '1' at the end is for the single grayscale channel
    img = np.expand_dims(img, axis=0)
    img = np.expand_dims(img, axis=-1) # Add the channel dimension

    # Prediction
    prediction = model.predict(img, verbose=0) # Use verbose=0 to clean up output
    class_id = np.argmax(prediction)
    label = class_labels[class_id]

    # Show prediction on the original color frame
    cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Hand Gesture Recognition", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()