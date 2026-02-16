# Fatigue-Detection
A real-time alertness monitoring system that uses MediaPipe FaceMesh and OpenCV to detect signs of drowsiness, yawning, and smiling. The program calculates metrics such as Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), and PERCLOS (percentage of eye closure) to estimate the user’s alertness level. It provides visual feedback and energy tracking
# Alertness Monitor

A real-time alertness monitoring system using **Python**, **OpenCV**, and **MediaPipe**.  
It detects drowsiness, yawning, and smiling by analyzing facial landmarks and calculates an energy score to estimate readiness.

## Features
- Eye Aspect Ratio (EAR) for eye closure detection
- Mouth Aspect Ratio (MAR) for yawning detection
- Smile detection based on mouth width
- PERCLOS (percentage of eye closure) calculation
- Energy tracking and readiness status visualization

## Installation
```bash
pip install opencv-python mediapipe numpy
