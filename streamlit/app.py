import streamlit as st
import joblib 
import albumentations as A
from PIL import Image
import numpy as np
from detec import detect
import time
from py import *
import cv2

    

transform = A.Compose([
    A.Resize(height=1125, width=1500),
])

st.title("Crowd Counting menggunakan Histogram of Oriented Gradient, Local Binary Pattern, dan Support Vector Machine")
option = st.selectbox(
    "Choose a model",
    ("Model 6", "Model 8", "Model 9"))

genre = st.radio(
    "Choose a input image",
    ["Upload Image", "Webcam"],
    index=0,
)


if genre == "Upload Image":
    uploaded_file = st.file_uploader("Choose a CSV file", accept_multiple_files=False, type=["jpg", "jpeg", "png"])    
elif genre == "Webcam":
    uploaded_file = st.camera_input("Take a picture")



if option == "Model 6":
    model = joblib.load("model_svm_with_hard_negatives6")
    if st.button('Detect Objects',type='primary') and uploaded_file is not None:
        img =np.array( Image.open(uploaded_file))
        img = transform(image=img)['image']
        st.image(img, caption='Uploaded Image.', use_column_width=True)
        with st.spinner('Wait for it...'):
            start_time = time.time()
            result, sumDetect = detect(model, img)
            end_time = time.time()
            total_sec = end_time - start_time
            time_minute = total_sec / 60
        st.write(f"sorry guys, I've been waiting for this process for {time_minute : .2f} minutes ({total_sec:.2f} seconds)")
        st.write("Number of detected objects: ", sumDetect)
        path = f"result/hasil-{time.time()}.jpg"
        cv2.imwrite(path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        st.image(result, caption='Detected Image.', use_column_width=True)
elif option == "Model 8":
    model = joblib.load("model_svm_with_hard_negatives8")
    if st.button('Detect Object',type='primary') and uploaded_file is not None:
        img =np.array( Image.open(uploaded_file))
        img = transform(image=img)['image']
        st.image(img, caption='Uploaded Image.', use_column_width=True)
        with st.spinner('Wait for it...'):
            start_time = time.time()
            result, sumDetect = detect(model, img)
            end_time = time.time()
            total_sec = end_time - start_time
            time_minute = total_sec / 60
        st.write(f"sorry guys, I've been waiting for this process for {time_minute : .2f} minutes  ({total_sec:.2f} seconds)")
        st.write("Number of detected objects: ", sumDetect)
        path = f"result/hasil-{time.time()}.jpg"
        cv2.imwrite(path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        st.image(result, caption='Detected Image.', use_column_width=True)
elif option == "Model 9":
    model = joblib.load("model_svm_with_hard_negatives9")
    if st.button('Detect Object',type='primary') and uploaded_file is not None:
        img =np.array( Image.open(uploaded_file))
        img = transform(image=img)['image']
        st.image(img, caption='Uploaded Image.', use_column_width=True)
        with st.spinner('Wait for it...'):
            start_time = time.time()
            result, sumDetect = detect(model, img)
            end_time = time.time()
            total_sec = end_time - start_time
            time_minute = total_sec / 60
        st.write(f"sorry guys, I've been waiting for this process for {time_minute : .2f} minutes  ({total_sec:.2f} seconds)")
        st.write("Number of detected objects: ", sumDetect)
        path = f"result/hasil-{time.time()}.jpg"
        cv2.imwrite(path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        st.image(result, caption='Detected Image.', use_column_width=True)
else:
    st.write("Please select a model")
