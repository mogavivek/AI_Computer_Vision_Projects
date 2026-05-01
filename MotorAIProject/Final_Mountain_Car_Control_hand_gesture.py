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
import gym


# Creating the environment and initialize the variables
env = gym.make("MountainCar-v0", render_mode='human')
env.reset()

# Loading the saved VGG16 model for further predictions
model = load_model('handgesture.h5')
# it will open the webcam
cap = cv2.VideoCapture(0)

while True:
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
    #print(pred[0][0])

    # the below if else loop is to understand the value of each class and also to save the output value for further use
    name = " "
    if (pred[0][0] > 0.1):
        name = 'right'
        final = 2

    elif (0.01 < pred[0][0] < 0.1):
        name = 'left'
        final = 0

    elif (pred[0][0] < 0.01):
        name = 'stop'
        final = 1
    label = final

    #print(label)
    # This will show the text whether gesture showing left, right or neutral
    cv2.putText(hand, name, (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Input', frame)

    # this below folder use to stop the program by pressing Q
    if cv2.waitKey(1) & 0xFF == ord('q'):       # q is to quit the program
        break

    # Start gym and use label as action
    env.render()
    action = label

    observation, reward, done, truncated, info = env.step(action)

    # Reset animation if goal is reached
    if done:
        observation, info = env.reset(return_info=True)

# releasing every task
cap.release()
cv2.destroyAllWindows()
