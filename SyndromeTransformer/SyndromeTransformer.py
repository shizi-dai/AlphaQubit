import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def print_to_file(*args, **kwargs):
    with open('output.txt', 'a') as f:  # 'a' 模式表示追加内容
        print(*args, **kwargs, file=f)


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


class MHAttentionWithBias(torch.nn.Module):
    '''
    d_b: the dim of attention bias
    H: the number of head
    d_attn: the dim of w_k and w_q
    d_mid: the dim of w_v
    '''
    def __init__(self, d_input, length, d_b=None, d_attn=None, d_mid=None, H=None):
        super(MHAttentionWithBias, self).__init__()

        if d_b is None:
            d_b = 10
        if d_attn is None:
            d_attn = d_input
        if d_mid is None:
            d_mid = d_input
        if H is None:
            H = int(np.sqrt(length*d_input))*5

        self.d_b = d_b
        self.d_input = d_input
        self.length = length
        self.H = H
        self.Y = []

        # Initialize the attention bias transformation matrix W_b
        self.W_b = torch.nn.Parameter(torch.randn(H, 1, d_b))
        self.B = torch.nn.Parameter(torch.randn([d_b, length, length]))

        # Initialize the output weight matrix and bias
        self.W_o = torch.nn.Parameter(torch.randn(d_input, d_mid*H))
        self.b_o = torch.nn.Parameter(torch.zeros(d_input))

        # Create multiple attention heads
        # self.attention_heads = [AttentionWithBias(d_input, length, d_attn, d_mid) for _ in range(H)]

        self.attention_heads = nn.ModuleList([
                AttentionWithBias(d_input=d_input, length=length, d_attn=d_attn, d_mid=d_mid)
                for _ in range(H)
                ])

    def forward(self, X, B=None):
        X = X
        # B with shape [d_b, l, l]
        if B == None:
            B = self.B
        # Step 1: Compute the transformed bias B'

        B_prime = torch.bmm(self.W_b.view(self.H,1,self.d_b), B.view(1,self.d_b,self.length*self.length).repeat([self.H,1,1])).view(self.H,self.length,self.length) # [h, l, l]

        # Step 2: Compute the attention outputs for all heads
        self.Y = []
        for h in range(len(self.attention_heads)):
            attention_head = self.attention_heads[h]
            # Select the corresponding bias slice for the current head
            B_prime_h = B_prime[h, :, :]
            # Compute the attention output for this head
            Y_h = attention_head(X, B_prime_h)
            self.Y.append(Y_h)

        # Step 3: Concatenate the outputs from all heads
        if X.ndimension() == 3:
            Y_concat = torch.cat(self.Y, dim=1)  # Concatenate along the feature dimension
        elif X.ndimension() == 2:
            Y_concat = torch.cat(self.Y, dim=0)
        else:
            print('MHAttentionWithBias: input X.shape error')
        # Step 4: Apply the output weight matrix and bias to obtain the final output
        V_tilde = torch.matmul(self.W_o, Y_concat) + self.b_o.view(-1, 1)

        return V_tilde


class GatedDenseBlock(torch.nn.Module):
    '''
    d_input: d_input == channels
    widening_factor: Hyper parameters,
    '''
    def __init__(self, d_input, d_output=None, widening_factor=None, device=None):
        super(GatedDenseBlock, self).__init__()

        if d_output is None:
            d_output = d_input

        if widening_factor is None:
            widening_factor = d_input*2
        else:
           assert widening_factor%2==0

        if device is None:
            device = torch.device('cpu')

        self.device = device
        self.d_input = d_input
        self.d_output = d_output
        # widening_factor must be even
        self.widening_factor = widening_factor

        # 线性变换矩阵和偏置项
        self.W1 = torch.nn.Parameter(torch.randn(widening_factor, d_input))
        self.b1 = torch.nn.Parameter(torch.zeros([widening_factor,1]))

        self.W2 = torch.nn.Parameter(torch.randn(d_output, widening_factor // 2))
        self.b2 = torch.nn.Parameter(torch.zeros([d_input,1]))

    def forward(self, X):
        X = torch.tensor(X)
        if X.ndimension()==2:
            X = X.unsqueeze(0)
        #print(f'X.shape: {X.shape}')
        batch_size = X.shape[0]
        length = X.shape[2]


        # 初始化输出
        Y = torch.zeros_like(X).to(self.device)     # [batch_size, channels, length]


        for l in range(length):
            # 步骤 2: 计算第 l 列的 Y
            temp_Y = torch.matmul(self.W1, X[:, :, l].unsqueeze(2)) + self.b1

            # 步骤 3: GELU 激活与相乘
            gated_Y = torch.mul(F.gelu(temp_Y[:, :self.widening_factor // 2, 0]),
                                temp_Y[:, self.widening_factor // 2:, 0])
            # print('gate_Y',gated_Y)

            # 步骤 4: 计算新的 Y
            temp_Y = torch.matmul(self.W2, gated_Y.view(batch_size, -1, 1)) + self.b2
            #print('temp_Y',temp_Y.shape)
            # print('Y[:,l] ',Y.shape)
            Y[:, :, l] = temp_Y.permute(0, 2, 1).view(batch_size, -1)

        return Y


class ScatteringResidualConvBlock(nn.Module):
    '''
    channels: equeal to d_input, channels == d_input
    d: code distance, d**2-1 == length
    L: the number of cnn layers
    c: a list with length L, has the form of, for example [channels, channels, not_channels, ...].
        we use 'c' to control how the cnn deal with input.
    '''
    def __init__(self, channels, d, cnn_num=None,  c=None, device = None):
        """
        Args:
            d (int): Code distance, defines grid size (d + 1) x (d + 1).
            c (list): List of output channels for each CNN layer.
            cnn_num (int): Number of CNN layers.
            channels (int): X.shape[1]
        """
        super(ScatteringResidualConvBlock, self).__init__()
        if cnn_num is None:
            cnn_num = 3
        if c is None:
            c = torch.zeros(1)
            c[0] = channels
            c = c.repeat(cnn_num)
            #print(f'c: {c.shape}')
        if device is None:
            device = torch.device('cpu')

        self.device = device
        self.d = d
        self.grid_size = d + 1
        self.L = cnn_num
        self.c = c
        self.channels = channels

        # Define CNN layers
        self.convs = nn.ModuleList()
        for l in range(cnn_num):
            if self.c[l] == self.channels:
                kernel_size = 3
                out_channels = self.channels
                self.convs.append(nn.Conv2d(
                    in_channels=self.channels,  # Use 1 channel for input
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size//2,
                    stride=1,
                ))
            else:
                kernel_size = 1
                out_channels = self.channels
                self.convs.append(nn.Conv1d(
                    in_channels=self.channels,  # Use 1 channel for input
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size//2,
                    stride=1,
                ))

        # Layer normalization for stability
        self.layer_norm_Y = nn.LayerNorm([self.grid_size, self.grid_size])
        self.layer_norm_X = nn.LayerNorm([self.d ** 2 - 1])

        # initial the Y of 'scatterTo2D'
        self.Y_zeros = torch.zeros(size = [self.channels, self.d+1, self.d+1]).to(self.device)
        # init the Z of 'GatherBackto1D'
        self.Z_zeros = torch.zeros(size = [self.channels, self.d*self.d - 1]).to(self.device)
        # Learned padding vector for locations with no stabilizer
        self.padding_vector = nn.Parameter(torch.randn(self.channels,self.grid_size, self.grid_size))
        self.padding_vector_zeros = torch.zeros(size=[self.channels,self.grid_size, self.grid_size]).to(self.device)

    def scatterTo2D(self, X, is_padding=False):
        '''

        :param X: with the shape [batch_size, channels, length]
        :param padding: the optional learned padding vector, with shape [channels, d+1, d+1]
        :return: Y, with shape [batch_size, channels, d+1, d+1]
        '''

        X = torch.tensor(X)
        if X.ndimension()==2:
            X.unsqueeze(0)

        batch_size = X.shape[0]
        channels = X.shape[1]
        length = X.shape[2]
        d = int(np.sqrt(length + 1))

        # Y = torch.zeros([batch_size, channels, d + 1, d + 1])
        Y = self.Y_zeros.unsqueeze(0).repeat([batch_size,1,1,1]).to(self.device)


        if is_padding:
            padding = self.padding_vector.unsqueeze(0)
        else:
            padding = self.padding_vector_zeros.unsqueeze(0)


        corrd = []
        for i in range(1, d):
            for j in range(1, d):
                corrd.append((i, j))
        for i in range(1, d - 1, 2):
            corrd.extend([(i, 0), (0, i + 1), (d, i), (i + 1, d)])

        index_stabilizer = -1
        for i in range(0, 2 * d + 1):
            if i <= d:
                for j in range(1, i + 2):
                    x, y = i - j + 1, j - 1
                    if (x, y) in corrd:
                        index_stabilizer += 1
                        Y[:, :, x, y] = X[:, :, index_stabilizer]
                    else:
                        Y[:, :, x, y] = padding[:, :, x, y]
            else:
                for j in range(1, 2 * d - i + 2):
                    x, y = d + 1 - j, i - d + j - 1
                    if (x, y) in corrd:
                        index_stabilizer += 1
                        Y[:, :, x, y] = X[:, :, index_stabilizer]
                    else:
                        Y[:, :, x, y] = padding[:, :, x, y]

        return Y

    def GatherBackto1D(self, Y):
        '''

        :param Y: (batch_size, channels, d+1, d+1)
        :return: Z: (batch_size, channels, length)
        '''

        batch_size = Y.shape[0]
        channels = Y.shape[1]
        d = Y.shape[2] - 1
        length = (Y.shape[2]-1)**2 - 1

        # Z = torch.zeros(size=[batch_size, channels, length])
        Z = self.Z_zeros.unsqueeze(0).repeat([batch_size, 1, 1])

        corrd = []
        for i in range(1, d):
            for j in range(1, d):
                corrd.append((i, j))
        for i in range(1, d - 1, 2):
            corrd.extend([(i, 0), (0, i + 1), (d, i), (i + 1, d)])

        index_stabilizer = -1
        for i in range(0, 2 * d + 1):
            if i <= d:
                for j in range(1, i + 2):
                    x, y = i - j + 1, j - 1
                    if (x, y) in corrd:
                        index_stabilizer += 1
                        Z[:, :, index_stabilizer] = Y[:, :, x, y]

            else:
                for j in range(1, 2 * d - i + 2):
                    x, y = d + 1 - j, i - d + j - 1
                    if (x, y) in corrd:
                        index_stabilizer += 1
                        Z[:, :, index_stabilizer] = Y[:, :, x, y]

        return Z

    def forward(self, X):
        """
        Forward pass for the syndrome decoder.

        Args:
            X (torch.Tensor): Input tensor of shape (batch_size, channels, d^2-1).

        Returns:
            Z (torch.Tensor): Output tensor of shape (batch_size, channels, d^2-1).
        """
        if X.ndimension()==2:
            X = X.unsqueeze(0)
        # Scatter to 2D grid
        Y = self.scatterTo2D(X,is_padding=True)     # (batch_size, channels, d+1, d+1)

        # Apply CNN layers
        for l, conv in enumerate(self.convs):
            if self.c[l] == self.channels:
                # print(f'Y.device: {Y.device}')
                # print(f'self.layer_norm_Y.device:{self.layer_norm_Y.device}')
                Y_ = self.layer_norm_Y(Y)
                Y_ = F.gelu(conv(Y_))
                #print(f'Y_ to Y_: {Y_.shape}')
            else:
                Y_ = conv(self.layer_norm_X(X))
                #print(f'X to Y_: {Y_.shape}')
                Y_ = self.scatterTo2D(Y_)

            # Residual connection
            Y = Y + Y_



        # Gather back to 1D
        Z = self.GatherBackto1D(Y)      # [batch_size, channels, length]

        return Z


class SyndromeTransformer(nn.Module):
    def __init__(self, channels, length, d_b=None, device = None):
        super(SyndromeTransformer, self).__init__()

        if device is None:
            device = torch.device('cpu')
        self.device = device

        self.channels = channels
        self.length = length
        self.d = int(np.sqrt(length+1))
        self.d_b = d_b

        self.layer_norm_X = nn.LayerNorm([self.length])
        self.layer_norm_Y = nn.LayerNorm([self.length])
        self.MHAttentionWithBias = MHAttentionWithBias(self.channels,self.length, self.d_b)
        self.GatedDenseBlock = GatedDenseBlock(self.channels, device=self.device)
        self.ScatteringResidualConvBlock = ScatteringResidualConvBlock(self.channels, self.d, device=self.device)

    def forward(self,X):
        '''

        :param X: decode state, [channels, length],
        :return: Y, decode state, [channels, length]
        '''
        X_ = self.layer_norm_X(X)
        X = X+self.MHAttentionWithBias(X_)
        X_ = self.layer_norm_Y(X)
        X = X+self.GatedDenseBlock(X_)
        X = self.ScatteringResidualConvBlock(X)

        return  X


class RNN(nn.Module):
    def __init__(self,channels, length, d_b=None, L=3,device = None):
        '''
        :param channels:
        :param length:
        :param d_b:
        :param L: the number of SyndromeTransformer layers
        '''
        super(RNN, self).__init__()

        if device is None:
            device = torch.device('cpu')
        self.device = device
        self.channels = channels
        self.length = length
        self.d = np.sqrt(length + 1)
        self.d_b = d_b
        self.L = L
        self.a = torch.tensor(2.0).to(self.device)

        self.SyndromeTransformer = SyndromeTransformer(self.channels, self.length,self.d_b,device=self.device)

    def forward(self,X,S):
        '''
        :param X: the decode state this rounds
        :param S: the decode state last rounds, the first rounds S is zero.
        :return:
        '''

        X = (X+S)/torch.sqrt(self.a)
        for i in range(0, self.L):
            X = self.SyndromeTransformer(X)
        return X


class StabilizerEmbedder(nn.Module):
    '''
    note: if input is [batch, measure_qubits, input_dim], use batch to compute
    stablizer represention get output.shape = [batch, measure_qubits, channels].
    if we want to use the output as the input of RNN, we need to permute it:
                            input = output.permute(0, 2, 1)
    :param input_dim: the num of measurements of a measure qubits, generally is 1.
    :param embed_dim: channels
    '''
    def __init__(self, input_dim, embed_dim, hidden_dim=None,res_block_num = None):
        super(StabilizerEmbedder, self).__init__()

        if hidden_dim is None:
            hidden_dim=64
        if res_block_num is None:
            res_block_num=2

        self.resnet_num = res_block_num
        # Linear layers for different input features
        self.measurement_linear = nn.Linear(input_dim, embed_dim)
        self.event_linear = nn.Linear(input_dim, embed_dim)
        self.leakage_linear = nn.Linear(input_dim, embed_dim)
        self.event_leakage_linear = nn.Linear(input_dim, embed_dim)

        # Embedding layer for stabilizer index
        self.index_embedding = nn.Embedding(num_embeddings=128, embedding_dim=embed_dim)

        # Residual network to process the summed embeddings
        self.resnetBlock = ResidualBlock(embed_dim,embed_dim)
        self.resnet = nn.ModuleList()
        for i in range(0,self.resnet_num):
            self.resnet.append(self.resnetBlock)
        # self.resnet = ResNet1D(ResidualBlock,[1,1],embed_dim,embed_dim)


    def forward(self, measurement, event, leakage, event_leakage, index):
        # Linear projections for each feature
        measurement_embed = self.measurement_linear(measurement)
        event_embed = self.event_linear(event)
        leakage_embed = self.leakage_linear(leakage)
        event_leakage_embed = self.event_leakage_linear(event_leakage)

        # Embedding for stabilizer index
        index_embed = self.index_embedding(index.int())

        # Sum all embeddings
        combined_embedding = (
            measurement_embed +
            event_embed +
            leakage_embed +
            event_leakage_embed +
            index_embed
        )   #

        # Pass through residual network
        combined_embedding = combined_embedding.permute(0,2,1)  # [batch, embed_dim, num_measurements]
        for i, resnetBlock in enumerate(self.resnet):
            combined_embedding = combined_embedding+resnetBlock(combined_embedding)
        combined_embedding = combined_embedding.permute(0, 2, 1) # [batch, num_measurements, embed_dim]
        # combined_embedding = combined_embedding + self.resnet(combined_embedding)
        output = combined_embedding
        return output


class ReadoutNetwork(nn.Module):
    def __init__(self, channels, stabilizer_length, resnet_blocks=3, device = None):
        super(ReadoutNetwork, self).__init__()

        if device is None:
            device = torch.device('cpu')
        self.device = device

        # Scatter to 2D parameters
        self.channels = channels
        self.stabilizer_length = stabilizer_length
        self.d = int(np.sqrt(stabilizer_length + 1))  # d is derived from stabilizer length
        self.Y_zeros = torch.zeros(size=[self.channels, self.d+1, self.d+1]).to(self.device)

        # Padding vector (optional)
        self.padding_vector = nn.Parameter(torch.zeros(channels, self.d + 1, self.d + 1))
        self.padding_vector_zeros = torch.zeros(size=[channels, self.d + 1, self.d + 1]).to(self.device)
        # 2x2 convolution
        self.conv2d = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=2, stride=1, padding=0)

        # Dimensionality reduction
        self.projection = nn.Linear(channels, 1)

        # rounds embed, let embedding_dim=self.d, becasue rounds must be added with 'pooled'(residual add)
        self.rounds_embedder = nn.Embedding(num_embeddings=100, embedding_dim=self.d)

        # Residual Network (ResNet)
        # self.resnet = self._build_resnet(1, resnet_blocks)
        self.resnet  = ResNet1D(ResidualBlock,[4,4],in_channels=1,num_classes=self.d)

        self.sigmoid = nn.Sigmoid()

    def _build_resnet(self, channels, numBlocks):
        layers = []
        for _ in range(numBlocks):
            layers.append(ResidualBlock(channels,channels))
        return nn.Sequential(*layers)

    def scatter_to_2d(self, X, is_padding=False):
        """
        Scatter operation to transform 1D decoder state to 2D spatial representation.

        :param X: Input tensor with shape [batch_size, channels, length]
        :param is_padding: Whether to use padding vector for invalid positions
        :return: 2D scattered tensor with shape [batch_size, channels, d+1, d+1]
        """
        X = torch.tensor(X)
        if X.ndimension() == 2:
            X = X.unsqueeze(0)

        batch_size = X.shape[0]
        channels = X.shape[1]
        length = X.shape[2]
        d = int(np.sqrt(length + 1))

        # Y = torch.zeros([batch_size, channels, d + 1, d + 1])
        Y = self.Y_zeros.unsqueeze(0).repeat([batch_size,1,1,1])

        if is_padding:
            padding = self.padding_vector.unsqueeze(0)
        else:
            # padding = torch.zeros([batch_size, channels, d + 1, d + 1])
            padding = self.padding_vector_zeros.unsqueeze(0)

        corrd = []
        for i in range(1, d):
            for j in range(1, d):
                corrd.append((i, j))
        for i in range(1, d - 1, 2):
            corrd.extend([(i, 0), (0, i + 1), (d, i), (i + 1, d)])

        index_stabilizer = -1
        for i in range(0, 2 * d + 1):
            if i <= d:
                for j in range(1, i + 2):
                    x, y = i - j + 1, j - 1
                    if (x, y) in corrd:
                        index_stabilizer += 1
                        Y[:, :, x, y] = X[:, :, index_stabilizer]
                    else:
                        Y[:, :, x, y] = padding[:, :, x, y]
            else:
                for j in range(1, 2 * d - i + 2):
                    x, y = d + 1 - j, i - d + j - 1
                    if (x, y) in corrd:
                        index_stabilizer += 1
                        Y[:, :, x, y] = X[:, :,index_stabilizer]
                    else:
                        Y[:, :, x, y] = padding[:, :, x, y]

        return Y

    def forward(self, decoder_state, rounds_number):
        """
        Forward pass for the readout network.

        :param decoder_state: Tensor with shape [batch_size, channels, length] (length is num of measure qubits)
        :param cycle_number: Tensor with shape [batch_size, 1] (ignored for simplicity in embedding)
        :return: Probability of error prediction
        """
        decoder_state = torch.tensor(decoder_state)
        if decoder_state.ndimension()==2:
            decoder_state = decoder_state.unsqueeze(0)
        batch_size = decoder_state.shape[0]
        channels = decoder_state.shape[1]
        length = decoder_state.shape[2]


        # Scatter to 2D

        decoder_state_2d = self.scatter_to_2d(decoder_state)    # [batch_size, channels, d+1, d+1]

        # Apply 2x2 convolution
        conv_out = self.conv2d(decoder_state_2d)    # [batch_size, channels, d, d]

        # Projection (dimensionality reduction)
        conv_out_flat = conv_out.permute(0, 2, 3, 1).reshape(batch_size, length+1, channels)     # [batch_size, d*d, channels]
        projected = self.projection(conv_out_flat)  # [batch_size, d*d, 1]
        projected = projected.view(batch_size, self.d, self.d)   # [batch_size, d, d]

        # Line mean pooling (along rows or columns)
        pooled = projected.mean(dim=2)      # [batch_size, d,]
        pooled = pooled.unsqueeze(1)        # [batch_size, 1, d], as the input of resnet
        #print(f'pooled.shape: {pooled.shape}')

        # rounds embed
        rounds_number = torch.tensor(rounds_number).view(1,1).repeat([batch_size,1]).to(self.device)
        #print(f'rounds_embed.shape: {rounds_number.shape}')
        rounds_embed = self.rounds_embedder(rounds_number)
        #print(f'rounds_embed.shape: {rounds_embed.shape}')

        # add the embed （before the pool or after the pool ? ）
        pooled = pooled + rounds_embed

        # Residual Network
        resnet_out = self.resnet(pooled)    # [batch_size, d,]

        # Final prediction (logits)
        # logits = resnet_out.view(batch_size,-1).mean(dim=1)  # [batch],Average over rows or columns
        logits = resnet_out.view(batch_size,-1)[:,0]

        logits = self.sigmoid(logits)
        return logits


# 定义一个一维残差块
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        # 第一个一维卷积层
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        # 第二个一维卷积层
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

# 定义一个一维残差网络,   暂且存放，后面再看
class ResNet1D(nn.Module):
    def __init__(self, block, layers, in_channels, num_classes):
        '''
        input: [batch, in_channels, anyNumber]
        :param block:
        :param layers:
        :param in_channels:
        :param num_classes: the output dim
        return: [batch, num_classes]
        '''
        super(ResNet1D, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x    # [batch, num_classes]


if __name__ == '__main__':
    # Example usage
    batch_size = 15
    d_input = 64
    d_attn = 32
    d_mid = 64
    d_b = 32
    length = 10  # Sequence length
    H = 10
    widening_factor = 8


    # Initialize model
    attention_layer = AttentionWithBias(d_input, length, d_attn, d_mid)
    attention_layers = MHAttentionWithBias(d_input, length, d_b, d_attn, d_mid, H)
    gate_layer = GatedDenseBlock(d_input,d_output=d_input,widening_factor=widening_factor)
    # Input sequence X (shape: d_input x length)
    X = torch.randn(batch_size, d_input, length)
    B = torch.randn(d_b,length,length)

    # Forward pass
    V_tilde = attention_layers(X,B)
    gate_output = gate_layer(X)

    print('X shape: ',X.shape)
    print("Updated representations V_tilde:", V_tilde.shape)
    print('gate_output', gate_output.shape)

    # test the ScatteringResidualConvBlock
    print('--------test the ScatteringResidualConvBlock---------------')
    d = 7 # code distance
    L = 3   # the number of symore transformers
    c = [32, 16, 32]  # Output channels for CNN layers
    batch_size = 15
    channels = 32
    d_b = 10    # the dim of atention bias

    model = ScatteringResidualConvBlock(channels=channels, d=d, cnn_num=L, c=c)
    X = torch.randn(batch_size, channels, d ** 2 - 1)  # Example input
    S = torch.randn(channels, d ** 2 - 1)
    RNN = RNN(channels, length = d ** 2 - 1, d_b=d_b, L=3)

    Y = RNN(X, S)

    Z = model(X)  # Forward pass
    print(f'x.shape: {X.shape}')
    print(f'Z.shape: {Z.shape}')  # Should be (channels, d ** 2 -1)
    print(f'Y.shape: {Y.shape}')

    print('------------------Test StabilizerEmbedder----------------------------- ')
    # Define dimensions
    input_dim = 1
    embed_dim = 32
    hidden_dim = 64


    # Initialize the embedder
    embedder = StabilizerEmbedder(input_dim, embed_dim, hidden_dim)

    # Dummy input tensors
    batch_size = 1
    measurement = torch.rand(batch_size, input_dim)
    event = torch.rand(batch_size, input_dim)
    leakage = torch.rand(batch_size, input_dim)
    event_leakage = torch.rand(batch_size, input_dim)
    index = torch.randint(0, embed_dim, (batch_size,))

    # Forward pass
    output = embedder(measurement, event, leakage, event_leakage, index)
    print("Output shape:", output.shape)

    print('-----------------test readout network-----------------')

    # Example usage
    batch_size = 15
    channels = 16
    stabilizer_length = 48  # Example length
    decoder_state = torch.randn(batch_size, channels, stabilizer_length)  # Batch size of 8
    cycle_number = torch.tensor([1])  # Dummy cycle number

    readoutNetwork = ReadoutNetwork(channels, stabilizer_length)
    predictions = readoutNetwork(decoder_state, cycle_number)
    print(predictions.shape)




