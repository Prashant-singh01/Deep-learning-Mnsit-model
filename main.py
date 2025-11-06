# main.py

from src.trainer import train_model
from src.predictor import predict_one_image

def main():
    print("MNIST Digit Classifier")
    print("1) Train model")
    print("2) Predict using saved model")
    choice = input("Enter 1 or 2: ").strip()

    if choice == '1':
        # You can change epochs by passing argument, e.g. train_model(epochs=10)
        train_model()
    elif choice == '2':
        # You can change which index to predict by passing index param
        index_str = input("Enter test image index (0-9999) or press Enter for 0: ").strip()
        index = int(index_str) if index_str else 0
        predict_one_image(index=index)
    else:
        print("Invalid choice. Exiting.")

if __name__ == "__main__":
    main()
