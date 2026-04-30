# CodeAlpha_Object-Detection-and-Tracking

This repository contains the source code for **Task 4: Object Detection and Tracking**, developed by S.Sai Krishna as part of the Artificial Intelligence Internship at CodeAlpha. 

The project implements a real-time vehicle detection and tracking pipeline using state-of-the-art Computer Vision models. It is built with an Object-Oriented architecture to ensure the code is modular, deployable, and production-ready.

##  Features
* **Real-Time Detection:** Utilizes YOLOv8 Nano (`yolov8n.pt`) for fast and accurate object bounding.
* **Persistent Tracking:** Employs YOLOv8's native tracking capabilities (BoT-SORT/ByteTrack) to assign and maintain unique IDs for moving objects across frames.
* **Smart Filtering:** Suppresses irrelevant COCO classes (e.g., pedestrians, animals) to strictly track traffic-relevant objects (Cars, Motorcycles, Buses, Trucks).
* **Dynamic Frame Processing:** Automatically resizes 4K/high-resolution video inputs to fit standard monitors, dramatically improving CPU inference speed without losing aspect ratio.
* **Robust Error Handling:** Validates file paths and safely releases system resources (VideoCapture, GUI windows) upon completion or manual exit.

##  Tech Stack
* **Python 3.9+**
* **Ultralytics (YOLOv8)** — Deep Learning detection and tracking
* **OpenCV (`opencv-python`)** — Video stream processing and UI annotation

##  Project Structure
```text
CodeAlpha_Vehicle_Tracking/
│
├── data/
│   └── traffic_demo.mp4       # Place your source video here
├── tracker.py                 # Main Object-Oriented pipeline script
├── requirements.txt           # Dependency list
└── README.md
