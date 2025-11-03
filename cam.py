# ------------------------------
# Hand Gesture Recognition Script
# ------------------------------

# Imports
import cv2
import imutils
import numpy as np
from sklearn.metrics import pairwise
from keras.models import load_model
from PIL import Image  # ✅ replaces scipy.misc.imresize

# Global background variable
bg = None


# ------------------------------
# Helper Functions
# ------------------------------

def run_avg(image, accumWeight):
    """
    Compute the running average over the background.
    """
    global bg
    if bg is None:
        bg = image.copy().astype("float")
        return
    cv2.accumulateWeighted(image, bg, accumWeight)


def segment(image, threshold=25):
    """
    Segment the hand region in the image.
    """
    global bg
    diff = cv2.absdiff(bg.astype("uint8"), image)
    thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)[1]
    (cnts, _) = cv2.findContours(thresholded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(cnts) == 0:
        return None
    else:
        segmented = max(cnts, key=cv2.contourArea)
        return (thresholded, segmented)


def _load_weights():
    """
    Load the pre-trained CNN model for gesture recognition.
    """
    try:
        model = load_model("gesture_cnn_model.h5")
        print(model.summary())
        return model
    except Exception as e:
        print(f"[ERROR] Unable to load model: {e}")
        return None


def getPredictedClass(model):
    """
    Predict the class of the saved thresholded image.
    """
    image = cv2.imread('Temp.png')
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ✅ Replace imresize with PIL Image resize
    img_pil = Image.fromarray(gray_image)
    img_pil = img_pil.resize((120, 100))  # width, height
    gray_image = np.array(img_pil)

    gray_image = gray_image.reshape(1, 100, 120, 1)
    gray_image = gray_image / 255.0  # normalize

    prediction = model.predict_on_batch(gray_image)
    predicted_class = np.argmax(prediction)

    # ✅ Gesture mapping
    classes = ["Blank", "OK", "Thumbs Up", "Thumbs Down", "Punch", "High Five"]
    return classes[predicted_class] if predicted_class < len(classes) else "Unknown"


# ------------------------------
# Main Script
# ------------------------------
if __name__ == "__main__":
    accumWeight = 0.5
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("[ERROR] Camera not accessible!")
        exit()

    fps = int(camera.get(cv2.CAP_PROP_FPS)) or 30
    top, right, bottom, left = 10, 350, 225, 590
    num_frames = 0
    model = _load_weights()
    k = 0

    print("[INFO] Starting camera feed... Press 'q' to quit.")

    while True:
        (grabbed, frame) = camera.read()
        if not grabbed:
            break

        frame = imutils.resize(frame, width=700)
        frame = cv2.flip(frame, 1)
        clone = frame.copy()

        roi = frame[top:bottom, right:left]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        if num_frames < 30:
            run_avg(gray, accumWeight)
            if num_frames == 1:
                print("[STATUS] please wait! calibrating...")
            elif num_frames == 29:
                print("[STATUS] calibration successful...")
        else:
            hand = segment(gray)
            if hand is not None:
                (thresholded, segmented) = hand
                cv2.drawContours(clone, [segmented + (right, top)], -1, (0, 0, 255), 2)

                if k % max(1, int(fps / 6)) == 0:
                    cv2.imwrite('Temp.png', thresholded)
                    predictedClass = getPredictedClass(model)
                    cv2.putText(clone, str(predictedClass), (70, 45),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                cv2.imshow("Thresholded", thresholded)

        k += 1
        num_frames += 1
        cv2.rectangle(clone, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.imshow("Video Feed", clone)

        keypress = cv2.waitKey(1) & 0xFF
        if keypress == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
