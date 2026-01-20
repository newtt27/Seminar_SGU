import numpy as np

# Hàm kích hoạt Sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Hàm tính đạo hàm Sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Lớp Neuron sử dụng hàm kích hoạt Sigmoid
class SimpleNeuronSigmoid:
    def __init__(self):
        self.w = np.random.rand()
        self.b = np.random.rand()
    
    def forward(self, input_data):
        self.input = input_data
        self.linear_output = self.w * self.input + self.b
        self.output = sigmoid(self.linear_output)
        return self.output
    
    def backward(self, error, learning_rate):
        # Tính gradient cho trọng số và bias
        d_output = error * sigmoid_derivative(self.output)

        # Cập nhật w và b
        self.w += learning_rate * d_output * self.input
        self.b += learning_rate * d_output


#Khỏi tạo neuron và data huấn luyện
neuron_sigmoid = SimpleNeuronSigmoid()
input_data = np.array([0.1, 0.2, 0.3, 0.4])
target_output = np.array([0.2, 0.4, 0.6, 0.8])
learning_rate = 0.1

#Huấn luyện neuron qua nhiều epoch
for epoch in range(1000):
    total_error = 0
    for x,y in zip(input_data, target_output):
        prediction = neuron_sigmoid.forward(x)
        error = y - prediction
        total_error += error ** 2
        neuron_sigmoid.backward(error, learning_rate)

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Error: {total_error: .4f}")

#Kiểm tra kết quả
for x in input_data:
    print(f"Input: {x}, Output (Sigmoid): {neuron_sigmoid.forward(x): .4f}")