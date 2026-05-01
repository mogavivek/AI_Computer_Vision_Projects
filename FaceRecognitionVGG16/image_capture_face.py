import cv2
import numpy as np

# Calling cascade file for face detection
faceCascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionVGG16/haarcascades/haarcascade_frontalface_default.xml")

# load the functions for extracting the images from webcam taken, the below class is useful for the collect only face not background

def face_extractor(crp):
    # Function detects faces and returns the cropped face
    # If no face detected, it returns the input images

    faces = faceCascade.detectMultiScale(crp, 1.3, 5)

    if faces is ():
        return None

    # Crop all faces around
    for (x, y, w, h) in faces:
        x = x-10
        y = y-10
        cropped_face = img[y:y+h+50, x:x+w+50]
    return cropped_face         # the cropped face will store in img

cap = cv2.VideoCapture(0)

# Starting the count with 0 which is necessary
count = 0


while True:

    success, img = cap.read()

    if face_extractor(img) is not None:
        count += 1

        # The below 400 is showing the size of the image
        face = cv2.resize(face_extractor(img), (400, 400))

        # Save the file in your specified directory with unique name
        file_name_path = './datasets/' + str(count) + '.jpg'
        cv2.imwrite(file_name_path, face)

        # Put count on images and display live count
        cv2.putText(face, str(count), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Face', face)

    else:
        print("Face not found")
        pass

    if cv2.waitKey(1) == 1 or count == 25:      # 1 is the enter key to close the program
        break


cap.release()
cv2.destroyAllWindows()
print("Picture collection complete")
