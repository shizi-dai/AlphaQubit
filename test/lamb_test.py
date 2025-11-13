import torch
import torch.nn as nn
from pytorch_lamb import Lamb

# 定义你的模型
class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        # 定义模型的层结构
        self.layer1 = nn.Linear(in_features=10, out_features=50)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(in_features=50, out_features=1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

# 实例化模型
model = MyModel()

# 定义损失函数
loss_function = nn.MSELoss()

# 创建LAMB优化器实例
optimizer = Lamb(model.parameters(), lr=0.001)  # lr是学习率

# 训练数据（这里只是一个示例，你需要用实际的数据替换它）
data = torch.randn(32, 10)  # 假设批量大小为32
targets = torch.randn(32, 1)

# 训练循环
for epoch in range(100):  # 进行100个训练周期
    # 前向传播
    outputs = model(data)
    loss = loss_function(outputs, targets)

    # 反向传播和优化
    optimizer.zero_grad()  # 清空之前的梯度
    loss.backward()        # 计算梯度
    optimizer.step()       # 更新参数

    print(f'Epoch {epoch+1}, Loss: {loss.item()}')
