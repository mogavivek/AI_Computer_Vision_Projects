# Importing libraries

import keras.utils
from PIL import Image
from keras.applications.vgg16 import preprocess_input
import base64
from io import BytesIO
import json
import random
import cv2
from keras.models import load_model
import keras
import numpy as np
import pandas as pd

# Loading the saved VGG16 model for further predictions
model = load_model('handgesture.h5')
# it will open the webcam
cap = cv2.VideoCapture(0)

# open output video or record video file stream
fourcc = cv2.VideoWriter_fourcc('X', 'V', 'I', 'D')
videoWriter = cv2.VideoWriter('video.mp4', fourcc, 1.0, (640, 480))

# The loop will run as per the requirement, If need 400 output values then loop value can change accordingly
i = 0
result = [] # this will store the output values
while i < 201:
    # reading the frame
    success, frame = cap.read()
    # flipping the camera to remove mirror effect
    frame = cv2.flip(frame, 1)
    # This will be the area of interest where I have to show the sign and model will predict
    cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
    hand = frame[40:400, 0:300]

    # expanding the array
    img_array = np.expand_dims(hand, axis=0)
    # predicting the hand gesture
    pred = model.predict_generator(img_array)

    # the below if else loop is to understand the value of each class and also to save the output value for further use
    name = " "
    if (pred[0][0] > 0.01):
        name = 'right'
        result.append("2")
        final = 2

    elif (0.001 < pred[0][0] < 0.01):
        name = 'left'
        result.append("0")
        final = 0

    elif (pred[0][0] < 0.001):
        name = 'stop'
        result.append("1")
        final = 1

    label = final
    print(label)
    # This will show the text whether gesture showing left, right or neutral
    cv2.putText(hand, name, (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Input', frame)
    # It will record the webcam
    videoWriter.write(frame)
    i = i + 1
    #print(i)

    # this below folder use to stop the program by pressing Q
    if cv2.waitKey(1) & 0xFF == ord('q'):       # q is to quit the program
        break

# This below line of code works to export the result list into a csv file which will be further use in mountain car game
my_data = pd.DataFrame({'x': result})
my_data.to_csv('hand_gesture_output.csv', index=False)

# releasing every task
videoWriter.release()
cap.release()
cv2.destroyAllWindows()
