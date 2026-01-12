# 🚧 Road Defect Detection using Deep Learning

## 📌 Project Overview
Road infrastructure is essential for safe and efficient transportation. Over time, roads deteriorate due to heavy traffic, environmental conditions, and insufficient maintenance, resulting in defects such as potholes, cracks, and surface irregularities. These defects pose safety risks to commuters and increase maintenance costs.

This project implements a Road Defect Detection System using Deep Learning and Computer Vision techniques. A YOLOv8-based object detection model is trained to identify road defects and deployed using a Streamlit web application for real-time detection through a live camera feed.

## 🎯 Objectives
- Automatically detect road surface defects  
- Reduce the need for manual road inspection  
- Improve road safety through early detection  
- Enable real-time defect monitoring  

## 🧠 Technologies Used
- Python  
- YOLOv8 (Ultralytics)  
- OpenCV  
- Streamlit  
- NumPy  
- Jupyter Notebook  

## 🗂️ Project Structure
Road-Defect-Detection/
│
├── app.py                 
├── Training.ipynb         
├── best.pt                
├── coco.txt               
└── README.md              

## ⚙️ Model Training
The road defect detection model is trained using YOLOv8.

Training includes:
- Dataset preparation and annotation  
- Image preprocessing and augmentation  
- Model training and validation  
- Saving trained weights as best.pt  

## 🖥️ Application Description
The Streamlit application performs real-time road defect detection using a webcam by loading the trained YOLOv8 model and displaying detected defects with bounding boxes, class labels, and confidence scores.

## ▶️ How to Run the Application

### Clone the Repository
git clone https://github.com/DevSyncAi/Road-Defect-Detection.git
cd Road-Defect-Detection

### Install Dependencies
pip install ultralytics opencv-python streamlit numpy

### Run the App
streamlit run app.py

## 📷 Output
- Real-time detection using webcam
- Bounding boxes and confidence scores displayed

## ⚠️ Notes
- Webcam must be connected  
- best.pt file should be present in the directory  
- GPU support is optional but recommended  

## 🔗 Project Repository
https://github.com/DevSyncAi/Road-Defect-Detection
