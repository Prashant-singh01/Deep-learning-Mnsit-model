# src/predictor.py

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

def predict_one_image(model_path="models/mnist_model.h5", index=0):
    """
    Load a saved model and predict on one image from the MNIST test set.
    Args:
        model_path: path to the saved Keras model file
        index: which test image to display and predict (0..9999)
    """
    # 1. Load model from disk
    model = tf.keras.models.load_model(model_path)

    # 2. Load test data (we only need the test set here)
    (_, _), (x_test, y_test) = mnist.load_data()
    x_test = x_test / 255.0

    # 3. Grab one image and its true label
    image = x_test[index]
    true_label = y_test[index]

    # 4. Show the image
    plt.imshow(image, cmap='gray')
    plt.title(f"True label: {true_label}")
    plt.axis('off')
    plt.show()

    # 5. Prepare image for model: model expects batch dimension (1, 28, 28)
    input_array = image.reshape(1, 28, 28)

    # 6. Predict: model.predict returns probabilities for each class (0-9)
    probs = model.predict(input_array)
    predicted_label = np.argmax(probs, axis=1)[0]
    confidence = np.max(probs)

    print(f"🔢 Predicted label: {predicted_label} (confidence {confidence:.3f})")
