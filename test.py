import pickle
import numpy as np
from numpy.linalg import norm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras import Sequential
import os
from sklearn.neighbors import NearestNeighbors


feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
filenames = pickle.load(open('filenames.pkl', 'rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False

model = Sequential([
    model,
    GlobalMaxPooling2D()
])

def extract_features(image_path, model):
    img = image.load_img(image_path, target_size = (224, 224))
    img_array = image.img_to_array(img) #3D
    expanded_img_array = np.expand_dims(img_array, axis=0) #4D
    preprocessed_img = preprocess_input(expanded_img_array) # converts to resnet compatible format RGB to BGR
    result = model.predict(preprocessed_img).flatten()
    normalized_result =  result/norm(result)
    return normalized_result

sample_files =[]
for file in os.listdir('sample'):
    sample_files.append(os.path.join('sample', file))

neighbors = NearestNeighbors(n_neighbors=5, algorithm='brute', metric='euclidean')
neighbors.fit(feature_list)

for file in sample_files:
    feature = extract_features(file, model)
    distances, indices = neighbors.kneighbors(feature_list)

    for rec in indices[0]:
        print(filenames[rec])




