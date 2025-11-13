import pickle
import torch

# 这是你要保存的列表
my_list = [1, 2, 3, 'a', 'b', 'c']

# 指定要保存的文件名
file_name = '../output/my_list.pkl'

# 使用'wb'（写入二进制）模式打开文件
with open(file_name, 'wb') as file:
    # 将列表序列化并写入文件
    pickle.dump(my_list, file)

a = torch.randn(size=[30,4])
print(f'a.mean.shape: {a.mean(dim=1).shape}')
print(f'a[:,0].shape: {a[:,0].shape}')
print(f'a.shape: {a.view(120,-1).shape}')

actul = torch.randn(size=[10])
actul = torch.nn.functional.sigmoid(actul)

pred = torch.randn(size= [10])
pred = torch.nn.functional.sigmoid(pred)
cretion  = torch.nn.BCELoss()
loss = cretion(actul, pred)
print(f'loss: {loss.item()}')


