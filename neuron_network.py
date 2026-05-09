import os
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import pickle

class Neuron:
    def __init__(self, numberofinputs):
        self.weights = np.random.randn(numberofinputs) * 0.1
        self.bias = np.random.randn() * 0.1
        self.output = 0.0
        self.input = 0.0
        self.last_inputs = None
        self.delta = 0.0

    def activate(self, inputs):
        self.last_inputs = inputs
        self.input = np.dot(inputs, self.weights) + self.bias
        self.output = sigmoid(self.input)
        return self.output

    def adjustweights(self, delta, learning_rate):
        for i in range(len(self.weights)):
            self.weights[i] += learning_rate * self.last_inputs[i] * delta
        self.bias += learning_rate * delta
    
    def activate_raw(self, inputs):
        self.last_inputs = inputs
        self.input = np.dot(inputs, self.weights) + self.bias
        self.output = self.input
        return self.output

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(np_array):
    e_x = np.exp(np_array - np.max(np_array))
    return e_x / e_x.sum()

class NeuralNetwork:
    def __inti__ (self, input_size, hidden_layer_size, hidden_layers_count, output_size):
        self.input = []
        self.hidden_layers = []
        self.output_neurons = []
        self.output = []
        self.output_softmax = []
        if input_size <= 0:
            input_size = 1
        if hidden_layer_size < 0:
            hidden_layer_size = 0
        if hidden_layers_count < 0:
            hidden_layers_count = 0
        if output_size <= 0:
            output_size = 1
    
    def creat_network(self, input_size, hidden_layer_size, hidden_layers_count, output_size):
        # Create hidden layers
        for layer_index in range(hidden_layers_count):
            if layer_index == 0:
                inputs_to_this_layer = input_size
            else:
                inputs_to_this_layer = hidden_layer_size

            hidden_layer = [Neuron(inputs_to_this_layer) for _ in range(hidden_layer_size)]
            self.hidden_layers.append(hidden_layer)

        # Create output layer
        self.output_neurons = [Neuron(hidden_layer_size) for _ in range(output_size)]
    
    def forward_pass(self, input_data):
        # input data to hidden layers
        for layer in self.hidden_layers:
            for neuron in layer:
                neuron.activate(input_data)
            # update input data to be the output of the last layer
            input_data = np.array([neuron.output for neuron in layer])
        
        # hidden layers to output layer
        for neuron in self.output_neurons:
            neuron.activate_raw(input_data)
        
        # apply softmax to output layer
        self.output = np.array([neuron.output for neuron in self.output_neurons])
        self.output_softmax = softmax(self.output)
    
    def backpropagation(self, correct_label, learning_rate):
        expected_output = np.zeros(len(self.output_neurons))
        expected_output[correct_label] = 1

        error = expected_output - self.output_softmax

        # Output layer delta for softmax output
        for i in range(len(self.output_neurons)):
            self.output_neurons[i].delta = error[i]

        # Save old output weights before updating
        old_output_weights = [neuron.weights.copy() for neuron in self.output_neurons]

        # Hidden layer deltas
        for layer_index in reversed(range(len(self.hidden_layers))):
            current_layer = self.hidden_layers[layer_index]

            for neuron_index in range(len(current_layer)):
                neuron = current_layer[neuron_index]

                hidden_error = 0.0

                if layer_index == len(self.hidden_layers) - 1:
                    # Last hidden layer gets error from output layer
                    for output_index in range(len(self.output_neurons)):
                        hidden_error += old_output_weights[output_index][neuron_index] * self.output_neurons[output_index].delta
                else:
                    # Earlier hidden layers get error from the next hidden layer
                    next_layer = self.hidden_layers[layer_index + 1]

                    for next_neuron in next_layer:
                        hidden_error += next_neuron.weights[neuron_index] * next_neuron.delta

                neuron.delta = hidden_error * neuron.output * (1 - neuron.output)

        # Update output layer
        for neuron in self.output_neurons:
            neuron.adjustweights(neuron.delta, learning_rate)

        # Update hidden layers
        for layer in self.hidden_layers:
            for neuron in layer:
                neuron.adjustweights(neuron.delta, learning_rate)

def save_network(hidden_layers, output_neurons, accuracy, name):
    folder = "saved_networks"
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, name + ".pkl")

    with open(path, "wb") as file:
        pickle.dump((hidden_layers, output_neurons, accuracy), file)

    print(f"Network saved to {path}")


def load_network(name):
    path = os.path.join("saved_networks", name + ".pkl")

    with open(path, "rb") as file:
        hidden_layers, output_neurons, accuracy = pickle.load(file)

    print(f"Network loaded from {path}")

    return hidden_layers, output_neurons, accuracy

def create_network(input_size, hidden_layer_size, hidden_layers_count, output_size, network_name):
    hidden_layers = []

    for layer_index in range(hidden_layers_count):
        if layer_index == 0:
            inputs_to_this_layer = input_size
        else:
            inputs_to_this_layer = hidden_layer_size

        hidden_layer = [Neuron(inputs_to_this_layer) for _ in range(hidden_layer_size)]
        hidden_layers.append(hidden_layer)

    output_neurons = [Neuron(hidden_layer_size) for _ in range(output_size)]

    save_network(hidden_layers, output_neurons, 0, network_name)

    return hidden_layers, output_neurons

def forward_pass(input_data, hidden_layers, output_neurons):
    current_inputs = input_data

    # Hidden layers use sigmoid
    for layer in hidden_layers:
        for neuron in layer:
            neuron.activate(current_inputs)

        current_inputs = np.array([neuron.output for neuron in layer])

    # Output layer uses raw values
    for neuron in output_neurons:
        neuron.activate_raw(current_inputs)

    # Softmax applied once to all raw output values
    output = softmax(np.array([neuron.output for neuron in output_neurons]))

    return output

def backpropagation(output, correct_label, hidden_layers, output_neurons, learning_rate):
    expected_output = np.zeros(10)
    expected_output[correct_label] = 1

    error = expected_output - output

    # Output layer delta for softmax output
    for i in range(len(output_neurons)):
        output_neurons[i].delta = error[i]

    # Save old output weights before updating
    old_output_weights = [neuron.weights.copy() for neuron in output_neurons]

    # Hidden layer deltas
    for layer_index in reversed(range(len(hidden_layers))):
        current_layer = hidden_layers[layer_index]

        for neuron_index in range(len(current_layer)):
            neuron = current_layer[neuron_index]

            hidden_error = 0.0

            if layer_index == len(hidden_layers) - 1:
                # Last hidden layer gets error from output layer
                for output_index in range(len(output_neurons)):
                    hidden_error += old_output_weights[output_index][neuron_index] * output_neurons[output_index].delta
            else:
                # Earlier hidden layers get error from the next hidden layer
                next_layer = hidden_layers[layer_index + 1]

                for next_neuron in next_layer:
                    hidden_error += next_neuron.weights[neuron_index] * next_neuron.delta

            neuron.delta = hidden_error * neuron.output * (1 - neuron.output)

    # Update output layer
    for neuron in output_neurons:
        neuron.adjustweights(neuron.delta, learning_rate)

    # Update hidden layers
    for layer in hidden_layers:
        for neuron in layer:
            neuron.adjustweights(neuron.delta, learning_rate)

def train_network(x_train, y_train, hidden_layers, output_neurons, learning_rate):
    correct = 0

    for nums in range(len(x_train)):
        output = forward_pass(x_train[nums], hidden_layers, output_neurons)

        predicted = np.argmax(output)

        if predicted == y_train[nums]:
            correct += 1

        backpropagation(output, y_train[nums], hidden_layers, output_neurons, learning_rate)

        print(
            f"training on sample {nums+1}/{len(x_train)} - output:{predicted} / e_output:{y_train[nums]}",
            end="\r"
        )

    print()
    accuracy = correct / len(x_train)
    print(f"Training complete. Accuracy: {accuracy:.2%}")
    return accuracy

def load_drawn_digit_image(image_name):
    image = Image.open(image_name).convert("L")  # grayscale

    # Resize to MNIST size
    image = image.resize((28, 28), Image.Resampling.LANCZOS)

    pixels = np.array(image)

    # Convert pixels from 0-255 to 0-1
    pixels = pixels / 255.0

    # Flatten 28x28 into 784 inputs
    return pixels.reshape(784)

def load_drawn_digit_image_invert(image_name):
    image = Image.open(image_name).convert("L")
    image = image.resize((28, 28), Image.Resampling.LANCZOS)

    pixels = np.array(image)

    # Invert: black digit on white background → white digit on black background
    pixels = 255 - pixels

    pixels = pixels / 255.0

    return pixels.reshape(784)

def predict_digit(input_data, hidden_layers, output_neurons):
    output = forward_pass(input_data, hidden_layers, output_neurons)
    predicted = np.argmax(output)

    print(f"the predicted number is: {predicted} with confidence {output[predicted]:.2%}")

    return predicted

def enter_network():
    learning_rate = 0.05
    choice = input("do you want to: \n1. create new network\n2. load old network\n")
    if choice == "1":
        name = input("enter network name to create: ")
        number_of_input_neurons = int(input("enter the number of input neurons (784 for number prediction): "))
        number_of_layers = int(input("enter the number of hidden layers: "))
        number_of_neurons_per_layer = int(input("enter the number of neurons per layer (64 for number prediction): "))
        number_of_output_neurons = int(input("enter the number of output neurons (10 for number prediction): "))
        hidden_layers, output_neurons = create_network(number_of_input_neurons, number_of_neurons_per_layer, number_of_layers, number_of_output_neurons, name)
        accuracy = 0
    elif choice == "2":
        name = input("enter network name to load: ")
        hidden_layers, output_neurons, accuracy = load_network(name)
        print(f"network loaded with" \
            f"\nnumber of hidden layers: {len(hidden_layers)}" \
            f"\nnumber of neurons per layer: {len(hidden_layers[0])}" \
            f"\naccuracy: {accuracy:.2%}")
        print()
    else:
        print("invalid choice, exiting.")
        return enter_network()
    return hidden_layers, output_neurons, learning_rate, accuracy, name

def use_network(hidden_layers, output_neurons, learning_rate, accuracy, name):
    choice = input("do you want to: \n1. train the network \n2. test network\n")
    if choice == "1":
        # load data
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x_train = x_train.reshape(60000, 784) / 255.0
        x_test = x_test.reshape(10000, 784) / 255.0

        choice = input("do you want to train" \
        "\n1. on the whole dataset (70000 samples)" \
        "\n2. on a subset (60000 samples)" \
        "\n3. on a smaller subset (10000 samples)" \
        "\n4. on the whole dataset 2 times (140000)"
        "\n")
        if choice == "1":
            input_data = np.concatenate((x_train, x_test), axis=0)
            output_data = np.concatenate((y_train, y_test), axis=0)
        elif choice == "2":
            input_data = x_train
            output_data = y_train
        elif choice == "3":
            input_data = x_test
            output_data = y_test
        elif choice == "4":
            input_data = np.concatenate((x_train, x_test), axis=0)
            input_data = np.concatenate((input_data, input_data), axis=0)
            output_data = np.concatenate((y_train, y_test), axis=0)
            output_data = np.concatenate((output_data, output_data), axis=0)
        else:
            print("invalid choice, exiting.")
            return use_network(hidden_layers, output_neurons, learning_rate, accuracy, name)

        accuracy = train_network(input_data, output_data, hidden_layers, output_neurons, learning_rate)
        save_network(hidden_layers, output_neurons, accuracy, name)
    elif choice == "2":
        test_network(hidden_layers, output_neurons, learning_rate, accuracy, name)
    else:
        print("invalid choice, exiting.")
        return use_network(hidden_layers, output_neurons, learning_rate, accuracy, name)
    return accuracy
            
def test_network(hidden_layers, output_neurons, learning_rate, accuracy, name):
    print("Note: Size: 280×280 or 100×100 is okay \nBackground: black \nDigit: white \nFile type: PNG")
    print()
    img_name = input("enter the name of the image (must be in the same prohram file) to start testing: ")
    number = int(input("what is the correct output number: "))
    choice = input("is the image bg black? y/n: ")
    if choice.lower() == "y":
        input_data = load_drawn_digit_image(img_name)
    elif choice.lower() == "n":
        input_data = load_drawn_digit_image_invert(img_name)
    else:
        print("invalid choice, exiting.")
        return test_network(hidden_layers, output_neurons, learning_rate, accuracy, name)

    predicted = predict_digit(input_data, hidden_layers, output_neurons)
    if predicted == number:
        print(f"the prediction is right: the image was {number} and the network predicted {predicted}")
    else:
        print(f"the prediction is wrong: the the image was {number} and the network predicted {predicted}")
    choice = input("do you want to make the network to learn it? y/n: ")
    if choice.lower() == "y":
        output = forward_pass(input_data, hidden_layers, output_neurons)
        backpropagation(output, number, hidden_layers, output_neurons, learning_rate)
        save_network(hidden_layers, output_neurons, accuracy, name)
        print("the network has learned the image")
    choice = input("do you want to test another image? y/n: ")
    if choice.lower() == "y":
        test_network(hidden_layers, output_neurons, learning_rate, accuracy, name)
    

def end_choice(hidden_layers, output_neurons, learning_rate, accuracy, name):
    choice = input("do you want to: \n1. stay in the same network \n2. create new one\n")
    if choice == "1":
        use_network(hidden_layers, output_neurons, learning_rate, accuracy, name)
    elif choice == "2":
        main()
    else:
        print("invalid choice, exiting.")
        return end_choice(hidden_layers, output_neurons, learning_rate, accuracy, name)

def main():
    print("neural network, digits recognition:")
    
    hidden_layers, output_neurons, learning_rate, accuracy, name = enter_network()
    accuracy = use_network(hidden_layers, output_neurons, learning_rate, accuracy, name)
    end_choice(hidden_layers, output_neurons, learning_rate, accuracy, name)

main()