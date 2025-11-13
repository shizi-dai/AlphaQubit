import torch
import torch.nn as nn
import torch.nn.functional as F  # 导入F模块
from torch.utils.data import TensorDataset

# 检查GPU是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
a = torch.ones(size=[1])
a[0] = 2
print(f'{torch.sqrt(a)}')


# 定义一个简单的模型
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()  # 简化super()调用
        self.conv1 = nn.Conv2d(1, 20, 5)
        self.conv2 = nn.Conv2d(20, 50, 5)
        self.fc1 = nn.Linear(50 * 4 * 4, 500)
        self.fc2 = nn.Linear(500, 10)
        self.zeros = torch.zeros(2,3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2, 2)  # 使用F.max_pool2d代替self.pool
        x = F.max_pool2d(F.relu(self.conv2(x)), 2, 2)  # 使用F.max_pool2d代替self.pool
        x = x.view(-1, 50 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 实例化模型
model = SimpleModel()

# 检查GPU是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 将模型移动到GPU
model.to(device)
model.to(device)

print('finesh')

# 假设我们有一些输入数据
input_data = torch.randn(1, 1, 28, 28)
output_data = torch.randn(1, 10)

dataset = TensorDataset(input_data,output_data)
data_loader = torch.utils.data.DataLoader(dataset,batch_size=1,pin_memory=True)
# 将输入数据也移动到GPU
input_data = input_data.to(device)

# 现在模型和数据都在GPU上，可以进行前向传播
output = model(input_data)

print(f'output.device: {output.shape}')