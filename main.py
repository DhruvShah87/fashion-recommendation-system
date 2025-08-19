import streamlit as st
import os
from PIL import Image
import numpy as np
from numpy.linalg import norm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras import Sequential
import pickle
from sklearn.neighbors import NearestNeighbors

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False

model = Sequential([
    model,
    GlobalMaxPooling2D()
])

feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
filenames = pickle.load(open('filenames.pkl', 'rb'))

neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
neighbors.fit(feature_list)

st.title('Fashion Recommender System')

def save_uploaded_file(uploaded_file):
    try:
        with open(os.path.join('uploads', uploaded_file.name), 'wb') as f:
            f.write(uploaded_file.getbuffer())
        return 1
    except:
        return 0

def feature_extraction(image_path, model):
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)  # 3D
    expanded_img_array = np.expand_dims(img_array, axis=0)  # 4D
    preprocessed_img = preprocess_input(expanded_img_array)  # converts to resnet compatible format RGB to BGR
    result = model.predict(preprocessed_img).flatten()
    normalized_result = result / norm(result)
    return normalized_result

def recommend(features):
    distances, indices = neighbors.kneighbors(features)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.image(filenames[indices[0][1]])

    with col2:
        st.image(filenames[indices[0][2]])

    with col3:
        st.image(filenames[indices[0][3]])

    with col4:
        st.image(filenames[indices[0][4]])

    with col5:
        st.image(filenames[indices[0][5]])


uploaded_file =  st.file_uploader('Choose an image')
if uploaded_file is not None:
    if save_uploaded_file(uploaded_file):
        display_image = Image.open(uploaded_file)
        st.image(display_image)
        image_path = os.path.join('uploads', uploaded_file.name)
        features = feature_extraction(image_path, model)

    else:
        st.header('Some Error Occured')