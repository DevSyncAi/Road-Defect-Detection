import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

# Load class list
with open(".\coco.txt", "r") as my_file:
    class_list = my_file.read().split("\n")

# Generate random colors for class list
detection_colors = [(np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255)) for _ in range(len(class_list))]

# Load YOLO model
model = YOLO(".\best.pt", "v8")

# Function to perform object detection
def detect_objects(frame):
    detect_params = model.predict(source=[frame], conf=0.55, save=False)
    DP = detect_params[0].numpy()
    for i in range(len(detect_params[0])):
        boxes = detect_params[0].boxes
        box = boxes[i]
        clsID = box.cls.numpy()[0]
        conf = box.conf.numpy()[0]
        bb = box.xyxy.numpy()[0]
        cv2.rectangle(
            frame,
            (int(bb[0]), int(bb[1])),
            (int(bb[2]), int(bb[3])),
            detection_colors[int(clsID)],
            3,
        )
        font = cv2.FONT_HERSHEY_COMPLEX
        cv2.putText(
            frame,
            class_list[int(clsID)] + " " + str(round(conf, 3)) + "%",
            (int(bb[0]), int(bb[1]) - 10),
            font,
            1,
            (255, 255, 255),
            2,
        )
    return frame

# Streamlit app
def main():
    st.title("Object Detection with YOLO")
    st.write("Click the 'Start' button to begin object detection.")

    if st.button("Start"):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Unable to open camera.")
            return

        st.write("Object detection started.")
        stop_button = st.button("Stop", key="stop_button")  # Unique key for the Stop button
        while cap.isOpened() and not stop_button:
            ret, frame = cap.read()

            if not ret:
                st.error("Unable to receive frame from camera.")
                break

            frame = cv2.resize(frame, (640, 480))
            frame = detect_objects(frame)

            # Display the resulting frame
            st.image(frame, channels="BGR", use_column_width=True)

            # Check for user input to stop
            stop_button = st.button("Stop", key="stop_button")  # Ensure the same key is used

    st.write("Object detection stopped.")
    cap.release()

if __name__ == "__main__":
    main()
