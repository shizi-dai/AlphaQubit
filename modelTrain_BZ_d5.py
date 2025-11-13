import torch
import torch.nn as nn
from pytorch_lamb import Lamb
from torch.utils.data import TensorDataset, random_split
import stim
import time
import pickle
import os
import sys


from AlpfaQubit.AlpfaQubit import AlpfaQubit
from AlpfaQubit.dataPreparation import dataPreparation

def print_to_file(*args, **kwargs):
    with open('output.txt', 'a') as f:  # 'a' 模式表示追加内容
        print(*args, **kwargs, file=f)

def saveFile(data, file_name):
    with open(file_name, 'wb') as file:
        # 将列表序列化并写入文件
        pickle.dump(data, file)

def dataSplit(input_data, output_data, split_ratios=None):
    """
    Splits the input and output data into training, validation, and test datasets.

    Parameters:
    input_data (Tensor): Input data tensor.
    output_data (Tensor): Output data tensor.
    split_ratios (list of float): List containing the ratios for training, validation, and test datasets.

    Returns:
    Tuple of TensorDataset: (train_dataset, val_dataset, test_dataset)
    """
    # Default split ratios if none provided
    if split_ratios is None:
        split_ratios = [0.8, 0.15]

    # Ensure the split ratios add up to 1
    if sum(split_ratios) > 1:
        raise ValueError("Split ratios must sum to 1 or less.")

    # Ensure the input and output data are tensors
    if not (isinstance(input_data, torch.Tensor) and isinstance(output_data, torch.Tensor)):
        raise TypeError("Input and output data must be PyTorch tensors.")

    # Ensure the input and output data have the same length
    if input_data.shape[0] != output_data.shape[0]:
        raise ValueError("Input and output data must have the same number of samples.")

    # Create a TensorDataset instance
    dataset = TensorDataset(input_data, output_data)

    # Calculate the size of each dataset
    total_size = len(dataset)
    a, b = split_ratios
    c = 1 - a - b  # Calculate test set ratio

    # Check if the sum of the split ratios is less than 1, if so, assign the rest to the test set
    if c < 0:
        raise ValueError("Split ratios must sum to 1 or less.")

    train_size = int(total_size * a)
    val_size = int(total_size * b)
    test_size = total_size - train_size - val_size

    # Split the dataset
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

    return train_dataset, val_dataset, test_dataset


# 清空标准输出缓冲区 (不清空的话可能有乱码发生)
sys.stdout.flush()

# 清空output文件
with open('output.txt', 'w') as file:
    # 通过不写入任何内容来清空文件
    file.write('')

# get the list of directory name that we need
rootPath = '../google_qec3v5_experiment_data/'
directoryAll = []
directory_with_bZ_d5 = []
fileAll = os.listdir(rootPath)
print(fileAll)
for entry in fileAll:
    if os.path.isdir(os.path.join(rootPath,entry)):
        directoryAll.append(entry)
print(directoryAll)

for entry in directoryAll:
    if 'bZ_d5' in entry:
        directory_with_bZ_d5.append(entry)
print(directory_with_bZ_d5)

data_all = []   # use the list dtype to save the input data, it's convenient
obs_actual_all = []
for entry in directory_with_bZ_d5:
    [data, obs_actual] = dataPreparation(rootPath=rootPath,directoryPath=entry+'/')

    # print(f'obs_actual.shape: {obs_actual.shape}')
    data_all.append(data)
    obs_actual_all.append(obs_actual.squeeze(dim=1)) # [batch,]

'''train_dataset, val_dataset, test_dataset = dataSplit(data_all[0],obs_actual_all[0])
train_loader = torch.utils.data.DataLoader(train_dataset,batch_size=32,shuffle=True)
print(f'lengthof train_loader: {len(train_loader)}')

for input,output in train_loader:
    print(f'input: {input.shape}')
    print(f'output: {output.shape}')
'''

# 分割数据集
train_dataset_list = []
val_dataset_list = []
test_dataset_list = []
for data, obs_actual in zip(data_all, obs_actual_all):
    train_dataset, val_dataset, test_dataset = dataSplit(data, obs_actual)
    train_dataset_list.append(train_dataset)
    val_dataset_list.append(val_dataset)
    test_dataset_list.append(test_dataset)

# 保存test_dataset
saveFile(data=test_dataset_list, file_name='output/test_dataset_list.pkl')

# initial model and opti
channels = 54
measure_qubits = 24



# 检查GPU是否可用
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device('cpu')
    print_to_file('device is cpu')
    # exit()

AlpfaQubit_bZ_d5 = AlpfaQubit(channels, measure_qubits, device=device)
# 移动模型到 gpu 上
AlpfaQubit_bZ_d5.to(device)



# 定义损失函数和优化器
criterion = nn.BCELoss()
optimizer = Lamb(AlpfaQubit_bZ_d5.parameters(), lr=0.001,weight_decay=1e-5)

# 初始化最低损失为一个很大的数
best_val_loss = float('inf')
# 训练模型
loss_epoch_train_list = []  #存储每次训练的损失
loss_epoch_val_list = []

loss_eachFile_train_list = []   # 存储每个文件上的损失
loss_eachFile_val_list = []
epochs = 120

# 记录训练开始的时间
start_time = time.time()
for epoch in range(epochs):
    print_to_file(f'------------------------------epochs: {epoch}------------------------')

    epochs_loss_train = 0.0
    epochs_loss_val = 0.0
    running_correct = 0
    total_samples = 0

    for train_dataset,val_dataset in zip(train_dataset_list,val_dataset_list):

        # 训练阶段
        AlpfaQubit_bZ_d5.train()

        # train_dataset 是通过上面的方法得到的训练数据集
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1024, shuffle=True, pin_memory=True)
        # 在训练集上训练模型
        train_loss = 0.0
        for data_train,obs_actual_train in train_loader:
            data_train,obs_actual_train = data_train.to(device),obs_actual_train.to(device)
            # data_train,obs_actual_train 已经在gpu上了（pin_memory）
            print_to_file(f'the data device: {data_train.device}')
            # 前向传播
            outputs = AlpfaQubit_bZ_d5(data_train)
            loss = criterion(outputs, obs_actual_train)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 计算准确率
            predicted = (outputs > 0.5).float()  # 将概率值转换为类别 (0 或 1)
            correct = (predicted == obs_actual_train).sum().item()
            running_correct += correct
            total_samples += obs_actual_train.size(0)

            # 存储每个batch的损失
            train_loss +=loss.item()
        train_loss = train_loss / len(train_loader)

        # 存储每个epoch的损失
        epochs_loss_train = epochs_loss_train + train_loss

        # 存储每个文件上的损失
        loss_eachFile_train_list.append(train_loss)
        print_to_file(f'loss_eachFile_train: {train_loss}')

        # 验证阶段
        AlpfaQubit_bZ_d5.eval()
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1024, shuffle=False, pin_memory=True)
        # 计算验证集上的损失
        with torch.no_grad():
            val_loss = 0
            for data_val, obs_actual_val in val_loader:
                data_val, obs_actual_val = data_val.to(device), obs_actual_val.to(device)


                outputs_val = AlpfaQubit_bZ_d5(data_val)
                val_loss_batch = criterion(outputs_val, obs_actual_val)
                val_loss += val_loss_batch.item()
            val_loss /= len(val_loader)

        # 存储验证损失
        epochs_loss_val = epochs_loss_val + val_loss
        # 存储每个文件上的损失
        loss_eachFile_val_list.append(val_loss)
        print_to_file(f'loss_eachFile_val: {val_loss}')

        # 记录每个文件夹运行结束花费的时间
        each_file_end_time = time.time()
        print_to_file(f"程序运行时间: {each_file_end_time - start_time} 秒")

    # 记录每个训练步运行结束花费的时间
    epoch_end_time = time.time()
    print_to_file(f"程序运行时间: {epoch_end_time - start_time} 秒")

    # 打印损失
    epochs_loss_train = epochs_loss_train / len(obs_actual_all)
    print_to_file(f'epochs:{epoch}, epochs_loss_train: {epochs_loss_train}')
    loss_epoch_train_list.append(epochs_loss_train)

    epochs_loss_val = epochs_loss_val / len(obs_actual_all)
    print_to_file(f'epochs:{epoch}, epochs_loss_val: {epochs_loss_val}')
    loss_epoch_val_list.append(epochs_loss_val)

    # 打印准确率
    epoch_accuracy = running_correct / total_samples
    print_to_file(f'epochs:{epoch}, epoch_accuracy:{epoch_accuracy:.4f}')

    # 如果当前验证损失更低，则保存模型
    if epochs_loss_val < best_val_loss:
        best_val_loss = epochs_loss_val

        # 保存模型
        torch.save(AlpfaQubit_bZ_d5, 'best_model.pth')
        print_to_file('Saved new best model')

    if (epoch + 1) % 1 == 0:
        print_to_file(f'Epoch [{epoch + 1}/{epochs}], Loss: {epochs_loss_train:.4f}')

loss_eachFile_test_list = []
running_correct = 0
total_samples = 0
for test_dataset in test_dataset_list:
    # 计算在测试数据集上的表现
    AlpfaQubit_bZ_d5.eval()
    loss_test = 0.0


    test_dataset_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False, pin_memory=True)

    for data_test,obs_actual_test in test_dataset_loader:
        data_test, obs_actual_test = data_test.to(device),obs_actual_test.to(device)

        outputs_test = AlpfaQubit_bZ_d5(data_test)
        loss = criterion(outputs_test, obs_actual_test)
        loss_test = loss_test + loss.item()

        # 计算准确率
        predicted = (outputs_test > 0.5).float()  # 将概率值转换为类别 (0 或 1)
        correct = (predicted == obs_actual_test).sum().item()
        running_correct += correct
        total_samples += obs_actual_test.size(0)

    loss_test = loss_test/len(test_dataset_loader)
    print_to_file(f'loss_test: {loss_test}')
    loss_eachFile_test_list.append(loss_test)

# 打印准确率
test_accuracy = running_correct/total_samples
print_to_file(f'each_file_test_accuracy: {test_accuracy:.4f}')

# 保存损失
saveFile(data=loss_epoch_train_list, file_name='output/loss_epoch_train_list.pkl')
saveFile(data=loss_epoch_val_list, file_name='output/loss_epoch_val_list.pkl')
saveFile(data=loss_eachFile_train_list, file_name='output/loss_eachFile_train_list.pkl')
saveFile(data=loss_eachFile_val_list, file_name='output/loss_eachFile_val_list.pkl')
saveFile(data=loss_eachFile_test_list, file_name='output/loss_eachFile_test_list.pkl')






