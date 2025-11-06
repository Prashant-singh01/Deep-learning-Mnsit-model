# src/model_builder.py

from tensorflow.keras import models, layers

def build_model():
    """
    Build and compile a simple neural network model for MNIST.
    Returns:
        A compiled Keras model ready to train.
    """
    model = models.Sequential([
        # Flatten layer: converts 28x28 2D image to 1D vector of length 784
        layers.Flatten(input_shape=(28, 28)),

        # Dense (fully connected) hidden layer with 128 neurons and ReLU activation
        layers.Dense(128, activation='relu'),

        # Output layer: 10 neurons (digits 0-9) with softmax to provide probabilities
        layers.Dense(10, activation='softmax')
    ])

    # Compile step tells the model:
    # - Which optimization algorithm (optimizer) to use
    # - Which loss function to minimize
    # - Which metrics to report during training
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
