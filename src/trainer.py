from src.dataset_loader import load_data
from src.model_builder import build_model
import matplotlib.pyplot as plt

def train_model():
    # ⿡ Load the data
    (x_train, y_train), (x_test, y_test) = load_data()

    # ⿢ Build the model
    model = build_model()

    # ⿣ Train the model
    history = model.fit(x_train, y_train, epochs=5, validation_split=0.1)

    # ⿤ Evaluate on test data
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"✅ Test accuracy: {test_acc:.4f}")

    # ⿥ Save the trained model
    model.save("models/mnist_model.h5")
    print("💾 Model saved successfully!")

    # ⿦ Plot training accuracy
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Progress')
    plt.legend()
plt.show()