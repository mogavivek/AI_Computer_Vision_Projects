# Importing useful libraries
import cv2
import os
import time
import uuid # This library use to give random name to images


def select_folder(folder):
    if folder == "train":
        image_path = "/Images/train"

        labels = ["stop", "right", "left"]
        # this depends on how many images are required as per the task
        num_img = 5

        for label in labels:
            os.makedirs("/Images/train/" + label)
            cap = cv2.VideoCapture(0)
            print("Collecting images for {} ".format(label))
            time.sleep(10)
            for img_number in range(num_img):
                suc, frame = cap.read()
                cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
                frame = frame[40:400, 0:300]
                image_name = os.path.join(image_path, label, label + "." + "{}.png".format(str(uuid.uuid1())))
                cv2.imwrite(image_name, frame)
                cv2.imshow('Input', frame)
                #cv2.imshow("ROI", frame[40:400, 0:300])
                time.sleep(2)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    elif folder == "test":
        image_path = "/Images/test"

        labels = ["stop", "right", "left"]
        num_img = 5

        for label in labels:
            os.makedirs("/Images/test/" + label)
            cap = cv2.VideoCapture(0)
            print("Collecting images for {} ".format(label))
            time.sleep(10)
            for img_number in range(num_img):
                suc, frame = cap.read()
                cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
                frame = frame[40:400, 0:300]
                image_name = os.path.join(image_path, label, label + "." + "{}.png".format(str(uuid.uuid1())))
                cv2.imwrite(image_name, frame)
                cv2.imshow('Input', frame)
                #cv2.imshow("ROI", frame[40:400, 0:300])
                time.sleep(2)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    elif folder == "validation":
        image_path = "/Images/validation"

        labels = ["stop", "right", "left"]
        num_img = 5

        for label in labels:
            os.makedirs("/Images/validation/" + label)
            cap = cv2.VideoCapture(0)
            print("Collecting images for {} ".format(label))
            time.sleep(10)
            for img_number in range(num_img):
                suc, frame = cap.read()
                cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
                frame = frame[40:400, 0:300]
                image_name = os.path.join(image_path, label, label + "." + "{}.png".format(str(uuid.uuid1())))
                cv2.imwrite(image_name, frame)
                cv2.imshow('Input', frame)
                #cv2.imshow("ROI", frame[40:400, 0:300])
                time.sleep(2)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":

    # Select to store the images in train folder / test folder / validation folder
    gesture = input("Select train / test / validation: ")
    output = select_folder(str(gesture))
