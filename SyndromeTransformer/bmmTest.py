import torch

# 示例输入
h, db, l = 3, 4, 5
A = torch.randn(h, db)           # [h, db]
B = torch.randn(db, l, l)        # [db, l, l]

# 调整 A 和 B 的形状以匹配 bmm
A_bmm = A.view(h, 1, db)         # [h, 1, db]
B_bmm = B.view(db,l*l).unsqueeze(0).repeat([h,1,1])   # [h, db, l * l]

# 执行批量矩阵乘法
C_bmm = torch.bmm(A_bmm, B_bmm)  # [h, 1, l * l]
C_bmm = C_bmm.view(h, l, l)      # [h, l, l]

print("Result shape (bmm):", C_bmm.shape)  # [h, l, l]


test = torch.zeros(size=[3,4])
test_mean = test.mean(dim=1)
print(f'test_mean.shape: {test_mean.shape}')


print('------------------test torch.matmul-----------------------')
A = torch.zeros(size=[5,3,1])
B = torch.zeros(size=[5,3,1])

C = torch.mul(A,B)
print(f'A.T:, {A.shape}')
print(f'C.shape: {C.shape}')

x = torch.tensor(4).view(1,1,1).repeat([10,1])
print(x.shape)
print(f'x: {x}')

