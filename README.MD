
# CivicSight AI

### AI-Powered Road Damage Detection and Repair Prioritization

## About the Project

CivicSight AI is a computer vision-based
application designed to identify road damage
and support road maintenance planning.

## Technologies Used

- Python
- YOLO11n
- OpenCV
- Streamlit
- Pandas
- NumPy
- Scikit-learn

## Detection Classes

1. Pothole
2. Crack
3. Manhole

## Project Features

- Road image upload
- Automatic damage detection
- Bounding box visualization
- Detection confidence
- Preliminary repair priority assessment
- Interactive web interface

## Project Structure

CivicSight-AI/
- dataset/
- models/
- notebooks/
- runs/
- src/
- train_model.py
- test_model.py
- app.py
- requirements.txt
- README.md

## Installation

Install dependencies:

pip install -r requirements.txt

## Train the Model

python train_model.py

## Run the Application

streamlit run app.py

## Model

YOLO11n object detection model.

## Project Status

Academic prototype under development.