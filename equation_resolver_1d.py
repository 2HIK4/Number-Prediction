import os
import numpy as np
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
        self.output = tanh(self.input)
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

def tanh(x):
    return np.tanh(x)

def save_network(hidden_layers, output_neurons, accuracy, precision, name):
    folder = "saved_networks_er"
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, name + ".pkl")

    with open(path, "wb") as file:
        pickle.dump((hidden_layers, output_neurons, accuracy, precision), file)

    print(f"Network saved to {path}")


def load_network(name):
    path = os.path.join("saved_networks_er", name + ".pkl")

    with open(path, "rb") as file:
        hidden_layers, output_neurons, accuracy, precision = pickle.load(file)

    print(f"Network loaded from {path}")

    return hidden_layers, output_neurons, accuracy, precision

def create_network(input_size, hidden_layer_size, hidden_layers_count, output_size, precision, network_name):
    hidden_layers = []

    for layer_index in range(hidden_layers_count):
        if layer_index == 0:
            inputs_to_this_layer = input_size
        else:
            inputs_to_this_layer = hidden_layer_size

        hidden_layer = [Neuron(inputs_to_this_layer) for _ in range(hidden_layer_size)]
        hidden_layers.append(hidden_layer)

    output_neurons = [Neuron(hidden_layer_size) for _ in range(output_size)]

    save_network(hidden_layers, output_neurons, 0, precision, network_name)

    return hidden_layers, output_neurons

def forward_pass(input_data, hidden_layers, output_neurons):
    current_inputs = input_data

    # Hidden layers use tanH
    for layer in hidden_layers:
        for neuron in layer:
            neuron.activate(current_inputs)

        current_inputs = np.array([neuron.output for neuron in layer])

    # Output layer uses raw values
    for neuron in output_neurons:
        neuron.activate_raw(current_inputs)

    # raw output values
    output = np.array([neuron.output for neuron in output_neurons])
    return output

def backpropagation(output, correct_output, hidden_layers, output_neurons, learning_rate):
    error = correct_output - output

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

            neuron.delta = hidden_error * (1 - neuron.output ** 2)

    # Update output layer
    for neuron in output_neurons:
        neuron.adjustweights(neuron.delta, learning_rate)

    # Update hidden layers
    for layer in hidden_layers:
        for neuron in layer:
            neuron.adjustweights(neuron.delta, learning_rate)

def train_network(train_range, train_samples, hidden_layers, output_neurons, learning_rate, accuracy, precision, name):
    correct = 0
    correct_10 = 0
    correct_50 = 0
    train_count = 0

    unlimited = train_samples == 0

    try:
        while unlimited or train_count < train_samples:
            a = np.random.randint(-train_range, train_range + 1)

            while a == 0:
                a = np.random.randint(-train_range, train_range + 1)

            b = np.random.randint(-train_range, train_range + 1)
            c = np.random.randint(-train_range, train_range + 1)

            input_data = np.array([a, b, c])
            output_data = np.array([(c - b) / a])

            output = forward_pass(input_data, hidden_layers, output_neurons)
            predicted = output[0]
            error = abs(output_data[0] - predicted)

            if error < precision:
                correct += 1
            if error < precision * 10:
                correct_10 += 1
            if error < precision * 50:
                correct_50 += 1

            backpropagation(output, output_data, hidden_layers, output_neurons, learning_rate)
            train_count += 1

            if train_count % 10000 == 0:
                current_accuracy = correct / train_count
                current_accuracy_10 = correct_10 / train_count
                current_accuracy_50 = correct_50 / train_count

                if unlimited:
                    sample_text = f"{train_count}/unlimited"
                else:
                    sample_text = f"{train_count}/{train_samples}"

                message = (
                    f"range:{-train_range},{train_range} | sample:{sample_text} | "
                    f"input: a={a}, b={b}, c={c} | "
                    f"output:{predicted:.4f} / expected:{output_data[0]:.4f} | "
                    f"error:{error:.4f} | accuracy,precisions:{precision}: {current_accuracy:.2%}, {precision*10}: {current_accuracy_10:.2%}, {precision*50}: {current_accuracy_50:.2%}"
                )
                print(message.ljust(200), end="\r")

            if train_count % 100000 == 0:
                current_accuracy = correct / train_count
                save_network(hidden_layers, output_neurons, current_accuracy, precision, name)

    except KeyboardInterrupt:
        print("\nTraining stopped by user. Saving current network...")

        accuracy = correct / train_count if train_count > 0 else 0
        save_network(hidden_layers, output_neurons, accuracy, precision, name)

        if unlimited:
            print(f"Saved after {train_count}/unlimited samples.")
        else:
            print(f"Saved after {train_count}/{train_samples} samples.")

        print(f"Current accuracy: {accuracy:.2%}")
        return accuracy

    print()

    accuracy = correct / train_count if train_count > 0 else 0
    print(f"Training complete. Accuracy: {accuracy:.2%}")

    save_network(hidden_layers, output_neurons, accuracy, precision, name)
    return accuracy


def predict_x(input_data, hidden_layers, output_neurons):
    output = forward_pass(input_data, hidden_layers, output_neurons)
    predicted = output[0]

    print(f"predicted x = {predicted:.4f}")

    return predicted

def enter_network():
    learning_rate = 0.005
    choice = input("do you want to: \n1. create new network\n2. load old network\n")
    if choice == "1":
        name = input("enter network name to create: ")
        number_of_input_neurons = int(input("enter the number of input neurons (3 for 1d equation resolver): "))
        number_of_layers = int(input("enter the number of hidden layers: "))
        number_of_neurons_per_layer = int(input("enter the number of neurons per layer: "))
        number_of_output_neurons = int(input("enter the number of output neurons (1 for 1d equation resolver): "))
        precision = float(input("enter the precision of output: "))
        hidden_layers, output_neurons = create_network(number_of_input_neurons, number_of_neurons_per_layer, number_of_layers, number_of_output_neurons, precision, name)
        accuracy = 0
    elif choice == "2":
        name = input("enter network name to load: ")
        hidden_layers, output_neurons, accuracy, precision = load_network(name)
        print(f"network loaded with" \
            f"\nnumber of hidden layers: {len(hidden_layers)}" \
            f"\nnumber of neurons per layer: {len(hidden_layers[0])}" \
            f"\naccuracy: {accuracy:.2%}")
        print()
    else:
        print("invalid choice, exiting.")
        return enter_network()
    return hidden_layers, output_neurons, learning_rate, accuracy, precision, name

def use_network(hidden_layers, output_neurons, learning_rate, accuracy, precision, name):
    choice = input("do you want to: \n1. train the network \n2. test network\n")
    if choice == "1":
        train_range = int(input("enter the range of training input\n(input: positive integer / training range: -input, +input)\nenter range: "))
        train_samples = int(input(
            "enter the number of training samples\n"
            "(0 for unlimited, it will pick random numbers from the range and stop when you press Ctrl+C)\n"
            "(note: it will not train on all possible samples)\n"
            "enter number of training samples: "
        ))
        accuracy = train_network(train_range, train_samples, hidden_layers, output_neurons, learning_rate, accuracy, precision, name)

    elif choice == "2":
        test_network(hidden_layers, output_neurons, learning_rate, accuracy, precision, name)
    else:
        print("invalid choice, exiting.")
        return use_network(hidden_layers, output_neurons, learning_rate, accuracy, precision, name)
    return accuracy
            
def test_network(hidden_layers, output_neurons, learning_rate, accuracy, precision, name):
    print("the equation is (ax + b = c)")
    input_a = int(input("enter the value of a: "))
    input_b = int(input("enter the value of b: "))
    input_c = int(input("enter the value of c: "))
    correct_output = float(input("what is the correct output: "))

    input_data = np.array([input_a, input_b, input_c])

    predicted = predict_x(input_data, hidden_layers, output_neurons)
    print(f"for the equation ax + b = c\n" \
        F"{input_a}x + {input_b} = {input_c}\n" \
        f"the correct output is x = {correct_output} / and the network predicted x = {predicted}")
    if abs(predicted - correct_output) < precision * 10:
        print(f"the prediction is close/right: correct output was {correct_output} and network predicted {predicted}")
    else:
        print(f"the prediction is wrong: correct output was {correct_output} and network predicted {predicted}")
    print(f"error = {abs(predicted - correct_output):.4f}")
    print()
    
    choice = input("do you want to make another test? y/n: ")
    if choice.lower() == "y":
        test_network(hidden_layers, output_neurons, learning_rate, accuracy, precision, name)
    

def end_choice(hidden_layers, output_neurons, learning_rate, accuracy, precision, name):
    choice = input("do you want to:" \
                   "\n1. stay in the same network" \
                   "\n2. create new one" \
                   "\n3. exit\n")
    if choice == "1":
        use_network(hidden_layers, output_neurons, learning_rate, accuracy, precision, name)
    elif choice == "2":
        main()
    elif choice == "3":
        return
    else:
        print("invalid choice, exiting.")
        return end_choice(hidden_layers, output_neurons, learning_rate, accuracy, precision, name)

def main():
    print("neural network, equation resolver:")
    
    hidden_layers, output_neurons, learning_rate, accuracy, precision, name = enter_network()
    accuracy = use_network(hidden_layers, output_neurons, learning_rate, accuracy, precision, name)
    end_choice(hidden_layers, output_neurons, learning_rate, accuracy, precision, name)

main()