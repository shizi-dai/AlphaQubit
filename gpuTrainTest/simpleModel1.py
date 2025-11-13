import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class AttentionWithBias(torch.nn.Module):
    def __init__(self, d_input, length, d_attn=None, d_mid=None):
        super(AttentionWithBias, self).__init__()

        if d_attn is None:
            d_attn = d_input
        if d_mid is None:
            d_mid = d_input

        # Initialize weight matrices and bias vectors for Q, K, V
        self.W_q = torch.nn.Parameter(torch.randn(d_attn, d_input))
        self.b_q = torch.nn.Parameter(torch.zeros(d_attn))

        self.W_k = torch.nn.Parameter(torch.randn(d_attn, d_input))
        self.b_k = torch.nn.Parameter(torch.zeros(d_attn))

        self.W_v = torch.nn.Parameter(torch.randn(d_mid, d_input))
        self.b_v = torch.nn.Parameter(torch.zeros(d_mid))

        # Initialize attention bias matrix B'
        self.B_prime = torch.nn.Parameter(torch.randn(length, length))

    def forward(self, X, B = None):

        if B is None:
            B = self.B_prime

        # X: shape: [d , l]
        # Step 1: Compute Q, K, and V
        Q = torch.matmul(self.W_q, X) + self.b_q.view(-1, 1)
        K = torch.matmul(self.W_k, X) + self.b_k.view(-1, 1)
        V = torch.matmul(self.W_v, X) + self.b_v.view(-1, 1)

        # Step 2: Compute the attention scores S
        # S = torch.matmul(K.T, Q) + self.B_prime
        if K.ndimension()==2:
            S = torch.matmul(K.permute(1, 0), Q) + B
        elif K.ndimension()==3:
            S = torch.matmul(K.permute(0, 2, 1), Q) + B
        else:
            print('AttentionWithBias: K.shape error')


        # Step 3: Apply softmax to the attention scores S
        S = S / torch.sqrt(torch.tensor(Q.shape[1], dtype=torch.float32))  # Scaling by sqrt(d_attn)
        S = F.softmax(S, dim=-1)

        # Step 4: Compute the updated values V', shape: [batch_size, d_mid, l]
        V_tilde = torch.matmul(V, S)

        return V_tilde



# 定义一个简单的模型
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()

        self.linear = nn.Linear(10, 1)

    def forward(self, x):
        return self.linear(x)

# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on {device}")

# 创建模型实例并将其移动到GPU
model = AttentionWithBias(d_input=10, length=5).to(device)

# 创建一个随机数据张量并将其移动到GPU
# 假设X的形状为[batch_size, d_input, sequence_length]
X = torch.randn(64, 10, 5).to(device)

# 确保输入的B也在GPU上（如果使用的话）
# B = torch.randn(length, length).to(device)

# 在GPU上运行模型
V_tilde = model(X)  # 如果使用自定义的B，可以传入: V_tilde = model(X, B)

print(V_tilde.shape)  # 应该输出[batch_size, d_mid, sequence_length]