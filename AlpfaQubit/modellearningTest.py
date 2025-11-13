import torch
import torch.nn as nn


class testModel(nn.Module):
    '''
    测试可变数据是否能训练模型
    '''
    def __init__(self,length):
        super(testModel,self).__init__()
        self.length = length
        self.RNN = nn.Linear(length,1)

    def forward(self,X):
        X = torch.tensor(X) # [batch, length*n+m]
        n = X.shape[1]//self.length

        output = torch.zeros(size=[X.shape[0],1])
        for i in range(0,n):
            output = output+self.RNN(X[:,self.length*i:self.length*(i+1)])
        return output


if __name__=='__main__':
    length = 49
    batch = 15
    n=4
    m=2

    n_test = 5
    m_test = 3

    X = torch.randn([batch, length*n+m])
    Y = torch.randn([batch,1])
    testModel = testModel(length)

    x_test = torch.randn([batch, length*n_test+m_test])
    y_test = torch.randn([batch, 1])


    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(testModel.parameters(), lr=0.01)

    # 训练模型
    epochs = 100
    for epoch in range(epochs):
        # 前向传播
        outputs = testModel(X)
        loss = criterion(outputs, Y)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

    for epoch in range(epochs):
        # 前向传播
        outputs = testModel(x_test)
        loss = criterion(outputs, y_test)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')


