import numpy as np
import matplotlib.pyplot as plt

#Hàm kích hoạt
def tanh(x):
    return np.tanh(x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

#Tham số
inputsize, hiddensize = 2,3

W_xh = np.random.randn(hiddensize, inputsize) * 0.1 #Trọng số đầu vào đến ẩn
W_hh = np.random.randn(hiddensize, hiddensize) * 0.1 #Trọng số ẩn đến ẩn
b_h = np.zeros((hiddensize, 1))
W_hy = np.random.randn(1, hiddensize) * 0.1 #Trọng số ẩn đến đầu ra
b_y = np.zeros((1, 1))

#Forward pass
def forward_pass(inputs):
    h = np.zeros((hiddensize, 1)) #h0
    for x in inputs:
        x = x.reshape(inputsize, 1)
        h = tanh(W_xh @ x + W_hh @ h + b_h) #Cập nhật trạng thái ẩn
        y = sigmoid(W_hy @ h + b_y)
        return y,h

#Dữ liệu giả lập
inputs = [np.array([0.5, 0.1]), np.array([0.2, 0.9]), np.array([0.7, 0.4])]
y_pred, h_final = forward_pass(inputs)
print("Dự đoán đầu ra:", y_pred)  