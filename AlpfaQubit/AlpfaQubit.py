import torch
import torch.nn as nn
import SyndromeTransformer.SyndromeTransformer as sdTf

def print_to_file(*args, **kwargs):
    with open('output.txt', 'a') as f:  # 'a' 模式表示追加内容
        print(*args, **kwargs, file=f)


class AlpfaQubit(nn.Module):
    def __init__(self, channels, measure_qubits, device=None):
        super(AlpfaQubit,self).__init__()
        if device is None:
            device = torch.device('cpu')
        self.device = device
        self.measure_qubits = measure_qubits
        self.channels = channels
        self.decode_S0 = torch.zeros(size=[self.channels, self.measure_qubits]).to(self.device)

        self.StabilizerEmbedder = sdTf.StabilizerEmbedder(input_dim=1, embed_dim=channels)
        self.RNN = sdTf.RNN(channels, measure_qubits,device=self.device)
        self.ReadoutNetwork = sdTf.ReadoutNetwork(channels,measure_qubits,device=self.device)

        # 打开文件，模式设置为'w'将会在写入时覆盖文件内容
        with open('output.txt', 'w') as file:
            # 通过不写入任何内容来清空文件
            file.write('')

    def forward(self,data):
        '''

        :param data: has the shape [batch, num_measurements, 5], with the 0~4 corresponding to
                    measurement, detectionEvents, leakge, leakgeEvents and index respectively.
                    num_measurements = measurement_qubits * rounds.
        :return obs_predict: [batch, 1] or [batch, num_observables]
        '''

        batch = data.shape[0]
        num_measurement = data.shape[1]
        rounds = num_measurement//self.measure_qubits
        # first, embed the input

        # second, input the data_embed to RNN, get the decode state
        Y = self.decode_S0.unsqueeze(0).repeat([batch,1,1])
        for i in range(0, rounds):
            #print_to_file(f'rounds: {i}')
            #print_to_file(f'Y: {Y[0,:,0]}')

            data_embed = self.StabilizerEmbedder(
                data[:, (i+0)*self.measure_qubits:(i+1)*self.measure_qubits, 0].unsqueeze(2),  # measurements, [batch, measure_qubits, input_dim=1]
                data[:, (i+0)*self.measure_qubits:(i+1)*self.measure_qubits, 1].unsqueeze(2),  # detectionEvents,
                data[:, (i+0)*self.measure_qubits:(i+1)*self.measure_qubits, 2].unsqueeze(2),  # leakge
                data[:, (i+0)*self.measure_qubits:(i+1)*self.measure_qubits, 3].unsqueeze(2),  # leakgeEvents
                data[:, (i+0)*self.measure_qubits:(i+1)*self.measure_qubits, 4],  # index
            )  # [batch, num_measurement, channels]
            data_embed = data_embed.permute(0, 2, 1)  # [batch, channels, measure_qubits]

            Y = self.RNN(data_embed, Y)
        # now we get the decode state Y of final round, the shape [batch, channels, measure_qubits]
        # next we can read out the error probability

        obs_predict = self.ReadoutNetwork(Y, rounds)


        return obs_predict


if __name__=='__main__':
    from dataPreparation import generateStabilizerIndex

    batch = 30
    channels = 3
    measure_qubits = 8
    rounds = 2

    measurements = torch.randn(size=[batch, measure_qubits*rounds])
    events = torch.randn(size=[batch, measure_qubits*rounds])
    leakge = torch.randn(size=[batch, measure_qubits*rounds])
    leakgeEvents = torch.randn(size=[batch, measure_qubits*rounds])
    index = generateStabilizerIndex(batch, measure_qubits, rounds)
    obs_actual = torch.randn(size=[batch])

    data = torch.zeros(size=[batch,rounds*measure_qubits,5])
    data[:, :, 0] = measurements
    data[:, :, 1] = events
    data[:, :, 2] = leakge
    data[:, :, 3] = leakgeEvents
    data[:, :, 4] = index

    alpfaQubit = AlpfaQubit(channels,measure_qubits)
    print(alpfaQubit)
    input("wait")

    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(alpfaQubit.parameters(), lr=0.01)

    # 训练模型
    epochs = 10
    for epoch in range(epochs):
        # 前向传播
        outputs = alpfaQubit(data)
        print(f'output.shape: {outputs.shape}')
        loss = criterion(outputs, obs_actual)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

    obs_predict = alpfaQubit(data)
    print(f'obs_predict.shape: {obs_predict.shape}')
    torch.save(alpfaQubit,'test.pth')

    model = torch.load('test.pth')
    predict = model(data)
    print(f'predict:{predict.shape}')
