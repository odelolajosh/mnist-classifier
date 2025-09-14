import os
import numpy as np
import matplotlib.pyplot as plt
from mnist import MnistDataloader
from datetime import datetime

input_path = './dataset'
training_images_filepath = os.join(input_path, 'train-images.idx3-ubyte')
training_labels_filepath = os.join(input_path, 'train-labels.idx1-ubyte')
test_images_filepath = os.join(input_path, 't10k-images.idx3-ubyte')
test_labels_filepath = os.join(input_path, 't10k-labels.idx1-ubyte')


def show_images(images, title_texts):
    """
    Helper function to show a list of images with their relating titles
    """
    cols = 5
    rows = int(len(images)/cols) + 1
    plt.figure(figsize=(30,20))
    index = 1    
    for x in zip(images, title_texts):        
        image = x[0]        
        title_text = x[1]
        plt.subplot(rows, cols, index)        
        plt.imshow(image, cmap=plt.cm.gray)
        if (title_text != ''):
            plt.title(title_text, fontsize = 15);        
        index += 1


def get_datasets():
    """
    Get training and test dataset
    """
    mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test
    }


def save_model(parameters, hyperparams, metrics=None, folder="models"):
    os.makedirs(folder, exist_ok=True)

    # Extract naming fields
    hidden_size = hyperparams.get("hidden_size", "X")
    epoch = hyperparams.get("epochs", "X")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Build filename
    filename = f"mnist_hidden{hidden_size}_epoch{epoch}_{timestamp}.npz"
    filepath = os.path.join(folder, filename)

    # Merge data
    all_data = {**parameters, **hyperparams}
    if metrics:
        all_data.update(metrics)

    # Save in one file
    np.savez(filepath, **all_data)
    print(f"✅ Model saved to {filepath}")

    return filepath


def load_model(filepath):
    data = np.load(filepath, allow_pickle=True)

    # Separate arrays vs scalars
    parameters = {k: v for k, v in data.items() if isinstance(v, np.ndarray) and v.ndim > 1}
    others = {k: v.item() if v.shape == () else v for k, v in data.items() if k not in parameters}

    return parameters, others
