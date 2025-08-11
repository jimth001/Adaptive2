"""
Author: sunwenxuan
"""

import torch
from ...basic.layers import FM, MLP, LR, EmbeddingLayer
from torch import nn
from torch.nn import Parameter, init
import torch.nn.functional as F

class VQLayer(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, commitment_cost=0.25):
        super(VQLayer, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, z):
        # 计算编码向量z与所有码本向量的距离
        # z: [batch_size, embedding_dim] -> [batch_size, 1, embedding_dim]
        # embedding.weight: [num_embeddings, embedding_dim] -> [1, num_embeddings, embedding_dim]
        # distances: [batch_size,1, embedding_dim] - [1, num_embeddings, embedding_dim] -> [batch_size, num_embeddings, embedding_dim] -> [batch_size, num_embeddings]
        distances = torch.sum((z.unsqueeze(1) - self.embedding.weight.unsqueeze(0))**2, dim=2)
        
        # 选择距离最小的码本向量索引
        z_q_idx = torch.argmin(distances, dim=1)
        
        # 根据索引获取码本向量
        z_q = self.embedding(z_q_idx)
        
        # 用"straight-through estimator"实现反向传播
        z_q = z.detach() + (z_q - z.detach())

        # 返回vqloss
        e_latent_loss = F.mse_loss(z_q.detach(), z)
        q_latent_loss = F.mse_loss(z_q, z.detach())
        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        return z_q, z_q_idx, vq_loss
class VQVAE(nn.Module):
    def __init__(self, input_size, commitment_cost=0.25,embedding_dim=64, num_embeddings=16, hidden_dims=[512,256]):
        super(VQVAE, self).__init__()
        self.input_size = input_size
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], embedding_dim)
        )

        # self.vq_layer = nn.Sequential(
        #     nn.Linear(embedding_dim, num_embeddings),
        #     nn.Softmax(dim=-1)
        # )
        self.vq_layer = VQLayer(embedding_dim, num_embeddings, self.commitment_cost)

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], input_size)
        )

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        z = self.encoder(x)
        z_q, z_q_idx, vq_loss = self.vq_layer(z)
        # z_q_idx = z_q.argmax(dim=-1)
        # z_q_onehot = F.one_hot(z_q_idx, self.num_embeddings).float()
        z_q_embed = self.embedding(z_q_idx)
        x_recon = self.decoder(z_q_embed)

        return x_recon, z_q_idx, vq_loss


# class VectorQuantizer(nn.Module):
#     def __init__(self, num_embeddings, embedding_dim, commitment_cost):
#         super(VectorQuantizer, self).__init__()
#         self.num_embeddings = num_embeddings
#         self.embedding_dim = embedding_dim
#         self.commitment_cost = commitment_cost

#         self.embeddings = nn.Embedding(num_embeddings, embedding_dim)
#         self.embeddings.weight.data.uniform_(-1 / self.num_embeddings, 1 / self.num_embeddings)

#     def forward(self, inputs):
#         # 将输入转换为 (batch, height * width, embedding_dim)
#         # inputs = inputs.permute(0, 2, 3, 1).contiguous()
#         input_shape = inputs.shape
#         flat_input = inputs.view(-1, self.embedding_dim)

#         # 计算最近的嵌入向量
#         distances = (torch.sum(flat_input ** 2, dim=1, keepdim=True)
#                      - 2 * torch.matmul(flat_input, self.embeddings.weight.t())
#                      + torch.sum(self.embeddings.weight ** 2, dim=1))
#         encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
#         encodings = torch.zeros(flat_input.shape[0], self.num_embeddings).to(inputs.device)
#         encodings.scatter_(1, encoding_indices, 1)
#         # 获取量化后的值
#         quantized = torch.matmul(encodings, self.embeddings.weight).view(input_shape)


#         # 计算损失
#         e_latent_loss = F.mse_loss(quantized.detach(), inputs)
#         q_latent_loss = F.mse_loss(quantized, inputs.detach())
#         loss = q_latent_loss + self.commitment_cost * e_latent_loss

#         # 量化后的值和损失
#         return quantized, loss

class BatchNormByIdx(nn.Module):
    def __init__(self, num_groups, num_features):
        super(BatchNormByIdx, self).__init__()
        self.num_groups = num_groups
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_groups, num_features))
        self.bias = nn.Parameter(torch.zeros(num_groups, num_features))
        self.running_mean = nn.Parameter(torch.zeros(num_groups, num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_groups, num_features), requires_grad=False)
        self.eps = 1e-5
        self.momentum = 0.1
    def forward(self, x_dict):
        x = x_dict[:,:-1]
        idx = x_dict[:,-1]
        idx = idx.to(torch.int64)
        if idx.min() < 0 or idx.max() >= self.num_groups:
            print('idx is in ({},{})'.format(idx.min(), idx.max()) )
            raise ValueError('idx should be in [0, num_groups)')
        idx_onehot = F.one_hot(idx, self.num_groups).float()
        
        if self.training:
            groups_count = idx_onehot.T.sum(dim=1, keepdim=True)
            mean = torch.matmul(idx_onehot.T, x) / groups_count
            running_mean = self.running_mean * (1 - self.momentum) + mean * self.momentum
            mean_full = torch.matmul(idx_onehot, running_mean)
            var = torch.matmul(idx_onehot.T, (x - mean_full) ** 2) / groups_count
            running_var = self.running_var * (1 - self.momentum) + var * self.momentum
            var_full = torch.matmul(idx_onehot, running_var)
        else:
            mean_full = torch.matmul(idx_onehot, self.running_mean)
            var_full = torch.matmul(idx_onehot, self.running_var)
        x_norm = (x - mean_full) / torch.sqrt(var_full + self.eps)
        weight_full = torch.matmul(idx_onehot, self.weight)
        bias_full = torch.matmul(idx_onehot, self.bias)
        x_out = x_norm * weight_full + bias_full
        return x_out


class LORALinear(nn.Module):

    def __init__(self, in_features, out_features, dims=None, num_groups=16, hidden_size=16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.hidden_size = hidden_size
        
        # 定义两组可学习的参数矩阵
        self.w1 = nn.Parameter(torch.randn(num_groups, in_features, hidden_size))
        self.w2 = nn.Parameter(torch.randn(num_groups, hidden_size, out_features))

        # 定义norm
        # self.norm = BatchNormByIdx(num_groups, out_features)

        # self.running_mean = torch.zeros(num_groups, out_features)
        # self.running_var = torch.ones(num_groups, out_features)
        self.running_mean = nn.Parameter(torch.zeros(num_groups, out_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_groups, out_features), requires_grad=False)

        self.weight = nn.Parameter(torch.ones(num_groups, out_features))
        self.bias = nn.Parameter(torch.zeros(num_groups, out_features))
        self.momentum = 0.1
        self.eps = 1e-4

        # 定义active
        self.active = nn.ReLU()
        
    def batch_norm_by_idx(self, x, idx):
        # batch_size = x.size(0)
        idx_onehot = F.one_hot(idx, self.num_groups).float() # [batch_size, num_groups]
        self.running_mean =self.running_mean.to(x.device)
        self.running_var = self.running_var.to(x.device)
        
        if self.training:
            groups_count = idx_onehot.T.sum(dim=1, keepdim=True) # [num_groups, 1]
            mean = torch.matmul(idx_onehot.T, x) / groups_count # [num_groups, out_features]
            
            self.running_mean = self.running_mean * (1 - self.momentum) + mean * self.momentum # [num_groups, out_features]
            mean_full = torch.matmul(idx_onehot, self.running_mean) # [batch_size, out_features]
            var = torch.matmul(idx_onehot.T, (x - mean_full) ** 2) / groups_count # [num_groups, out_features]
            self.running_var = self.running_var * (1 - self.momentum) + var * self.momentum # [num_groups, out_features]
            var_full = torch.matmul(idx_onehot, self.running_var) # [batch_size, out_features]
        else:
            mean_full = torch.matmul(idx_onehot, self.running_mean)
            var_full = torch.matmul(idx_onehot, self.running_var)
        
        # running_mean= running_mean * (1 - self.momentum) + mean * self.momentum # [num_groups, out_features]
        # running_var = running_var * (1 - self.momentum) + var * self.momentum # [num_groups, out_features]

        x_norm = (x - mean_full) / torch.sqrt(var_full + self.eps) # [batch_size, out_features]
        
        weight_full = torch.matmul(idx_onehot, self.weight) # [batch_size, out_features]
        bias_full = torch.matmul(idx_onehot, self.bias) # [batch_size, out_features]
        x_out = x_norm * weight_full + bias_full # [batch_size, out_features]
        return x_out

    def batch_norm(self,x,idx):
        for i in range(self.num_groups):
            mask = (idx == i)
            if mask.sum() > 5:
                x[mask] = F.batch_norm(x[mask], self.running_mean[i], self.running_var[i], 
                                    self.weight[i], self.bias[i], training=self.training, 
                                    momentum=self.momentum, eps=self.eps)
        return x

    def forward(self, x_dict):

        x_input = x_dict[:,:-1]
        idx = x_dict[:,-1]
        idx = idx.to(torch.int64)


        w1_full = torch.gather(self.w1, 0, idx[:, None, None].expand(-1, self.in_features, self.hidden_size)) # [batch_size, in_features, out_features]
        w2_full = torch.gather(self.w2, 0, idx[:, None, None].expand(-1, self.hidden_size, self.out_features))
        
        x_input = x_input.unsqueeze(1)
        output = torch.matmul(x_input, w1_full)
        output = torch.matmul(output, w2_full)
        output = output.squeeze(1) # + b_full
        # 执行batch_norm
        # output = self.batch_norm_by_idx(output, idx)
        output = self.batch_norm(output, idx)
        # 执行激活
        output = self.active(output)
        # 把idx加入到输出中
        idx = idx.unsqueeze(1).float()
        output = torch.cat([output, idx], dim=1)
        
        return output

class da_network(nn.Module):
    def __init__(self, in_features, out_features, dims=None, num_groups=16, hidden_size=16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.hidden_size = hidden_size

        # 定义可学习的参数矩阵
        self.w = nn.Parameter(torch.randn(num_groups, in_features, hidden_size))

        self.active = nn.ReLU()

    def forward(self, x_dict):
        x_input = x_dict[:,:-1]
        idx = x_dict[:,-1]
        idx = idx.to(torch.int64)

        w_full = torch.gather(self.w, 0, idx[:, None, None].expand(-1, self.in_features, self.hidden_size))
        x_input = x_input.unsqueeze(1)
        output = torch.matmul(x_input, w_full)
        output = output.squeeze(1)
        output = self.active(output)
        idx = idx.unsqueeze(1).float()
        output = torch.cat([output, idx], dim=1)
        return output

class A2(nn.Module):
    def __init__(self, sparse_features, dense_features, mlp_params, commitment_cost=0.25, detach_vqvae=False, embedding_dim=64, num_embeddings=16):
        super(A2, self).__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        self.commitment_cost = commitment_cost
        self.detach_vqvae = detach_vqvae
        self.sparse_dim = sum([fea.embed_dim for fea in sparse_features])
        self.dense_dim = sum([fea.embed_dim for fea in dense_features])
        self.full_dim = self.sparse_dim + self.dense_dim
        self.embedding = EmbeddingLayer(sparse_features+dense_features)
        self.mlp = MLP(self.full_dim, mlp_params)
        self.vqvae_net = VQVAE(self.full_dim, commitment_cost=self.commitment_cost, embedding_dim=embedding_dim, num_embeddings=num_embeddings)
        self.lora_net = nn.Sequential(
            LORALinear(self.full_dim, 128),
            LORALinear(128, 128),
            LORALinear(128, 128),
        )
        self.fusion_net = LR(129, sigmoid=True)
    def forward(self, x):
        input_sparse = self.embedding(x, self.sparse_features, squeeze_dim=True)
        input_dense = self.embedding(x, self.dense_features, squeeze_dim=True)
        input_main = torch.cat([input_sparse, input_dense], dim=1)
        # input_vqvae = input_main.detach()
        if self.detach_vqvae:
            input_vqvae = input_main.detach()
        else:
            input_vqvae = input_main

        x_recon, z_q_idx, vq_loss = self.vqvae_net(input_vqvae)
        recon_loss = F.mse_loss(x_recon, input_main)
        vqvae_loss = recon_loss + vq_loss

        main_x = self.mlp(input_main)
        z_q_idx = z_q_idx.unsqueeze(1)
        lora_dict = torch.cat([input_main, z_q_idx], dim=1)
        lora_x = self.lora_net(lora_dict)

        out = torch.add(main_x, lora_x)
        output = self.fusion_net(out)
        output = output.squeeze(1)
        return output, vqvae_loss

class ADA(nn.Module):
    def __init__(self, sparse_features, dense_features, mlp_params, commitment_cost=0.25, detach_vqvae=False, embedding_dim=64, num_embeddings=16):
        super(ADA, self).__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        self.detach_vqvae = detach_vqvae
        self.sparse_dim = sum([fea.embed_dim for fea in sparse_features])
        self.dense_dim = sum([fea.embed_dim for fea in dense_features])
        self.full_dim = self.sparse_dim + self.dense_dim
        self.embedding = EmbeddingLayer(sparse_features+dense_features)
        self.mlp = MLP(self.full_dim, mlp_params)
        self.vqvae_net = VQVAE(self.full_dim, commitment_cost=commitment_cost, embedding_dim=embedding_dim, num_embeddings=num_embeddings)
        self.da_net = nn.Sequential(
            da_network(self.full_dim, 16),
            da_network(16, 16),
            da_network(16, 16),
        )
        self.da_last = nn.Linear(16,128)
        self.fusion_net = LR(128,sigmoid=True)
    def forward(self,x):
        input_sparse = self.embedding(x, self.sparse_features, squeeze_dim=True)
        input_dense = self.embedding(x, self.dense_features, squeeze_dim=True)
        input_main = torch.cat([input_sparse, input_dense], dim=1)
        # input_vqvae = input_main.detach()
        if self.detach_vqvae:
            input_vqvae = input_main.detach()
        else:
            input_vqvae = input_main
    
        x_recon, z_q_idx, vq_loss = self.vqvae_net(input_vqvae)
        recon_loss = F.mse_loss(x_recon, input_main)
        vqvae_loss = recon_loss + vq_loss

        main_x = self.mlp(input_main)
        z_q_idx = z_q_idx.unsqueeze(1)
        da_dict = torch.cat([input_main, z_q_idx], dim=1)
        da_x = self.da_net(da_dict)
        da_x = da_x[:,:-1]
        da_out = self.da_last(da_x)

        out = torch.add(main_x, da_out)
        output = self.fusion_net(out)
        output = output.squeeze(1)
        return output, vqvae_loss




        

class ADIN(nn.Module):
    '''
    需要实现的功能是：
    1. 主网络
    2. 根据某个domain特征分发样本的副网络
    3. 副网络要内部batch_norm
    '''
    def __init__(self, sparse_features, dense_features, mlp_params, domain_num):
        super(ADIN, self).__init__()
        self.domain_num = domain_num
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        self.sparse_dim = sum([fea.embed_dim for fea in sparse_features])
        self.dense_dim = sum([fea.embed_dim for fea in dense_features])
        self.full_dim = self.sparse_dim + self.dense_dim
        self.embedding = EmbeddingLayer(sparse_features+dense_features)
        self.main_net = MLP(self.full_dim, **mlp_params)
        self.adin_net = nn.ModuleList([MLP(self.full_dim, **mlp_params) for _ in range(domain_num)])
        self.fusion_net = LR(128, sigmoid=True)

    def forward(self,x):
        x_sparse = self.embedding(x, self.sparse_features, squeeze_dim=True)
        x_dense = self.embedding(x, self.dense_features, squeeze_dim=True)
        x_main = torch.cat([x_sparse, x_dense], dim=1)
        # 还原出domain idx
        domain_idx = torch.ceil(x_dense[:,1]*6).to(torch.int32)
        # print(f'domain_idx unique in train: {domain_idx.unique()}')
        # print(f'scaled domain_idx: {x_dense[:,1].unique()}')
        # idx_mid = (x_dense[:,1] == 0.5)
        # print(f'idx_mid: {idx_mid.sum()}')
        # exit(0)
        main_output = self.main_net(x_main)

        for i in range(self.domain_num):
            mask = (domain_idx == i)
            if mask.sum() > 5:
                main_output[mask] += self.adin_net[i](x_main[mask])
                
        output = self.fusion_net(main_output)
        output = output.squeeze(1)
        return output
    
class ExpertNet(nn.Module):
    '''
    output: [batch_size, out_features]
    '''
    def __init__(self, in_features, out_features, hidden_dim=[]):
        super().__init__()
        if len(hidden_dim) == 0:
            self.mlp = MLP(in_features, dims=[out_features], output_layer=False, dropout=0.2, activation='relu')
        else:
            # print(f'ExpertNet in_features: {in_features}, out_features: {out_features}, hidden_dim: {hidden_dim}')
            self.mlp = MLP(in_features, dims=hidden_dim+[out_features], output_layer=False, dropout=0.2, activation='relu')

    def forward(self, x):
        return self.mlp(x)
class GateNet(nn.Module):
    '''
    output: [batch_size, num_experts]
    '''
    def __init__(self, in_features, num_experts, hidden_size=32):
        super().__init__()
        self.hidden_size = hidden_size
        self.gate = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.gate(x)
class CGCNet(nn.Module):
    '''
    功能：
    1. 专家网络
    2. 门控网络
    3. 组合连接
    '''
    def __init__(self, in_features, out_features, hidden_dim, num_experts):
        super(CGCNet, self).__init__()
        # self.in_features = in_features
        # self.out_features = out_features
        # self.num_experts = num_experts
        # print(f'CGCNet in_features: {in_features}, out_features: {out_features}, hidden_dim: {hidden_dim}, num_experts: {num_experts}')

        self.experts = nn.ModuleList([ExpertNet(in_features, out_features, hidden_dim) for _ in range(num_experts)])
        self.gates = GateNet(in_features, num_experts)

    def forward(self, x):
        # experts_output = torch.stack([expert(x) for expert in self.experts])
        experts_output = [expert(x) for expert in self.experts] # [num_experts, batch_size, out_features]
        # for expert_output in experts_output:
        #     print(f'expert output shape: {expert_output.shape}')
        gates_output = self.gates(x) # [batch_size, num_experts]
        # expert output 加权求和
        weighted_output = [gates_output[:, i:i+1] * expert_result for i, expert_result in enumerate(experts_output)]
        output = torch.sum(torch.stack(weighted_output), dim=0)
        # print(f'CGC output shape: {output.shape}')
        return output

class PLE(nn.Module):
    '''
    功能：
    多个CGCNet的组合,为了保证计算量，每个CGC仅为一层mlp
    '''
    def __init__(self, sparse_features, dense_features, dnn_dim, num_experts, num_layers):
        super(PLE, self).__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        self.sparse_dim = sum([fea.embed_dim for fea in sparse_features])
        self.dense_dim = sum([fea.embed_dim for fea in dense_features])
        self.full_dim = self.sparse_dim + self.dense_dim

        self.embedding = EmbeddingLayer(sparse_features+dense_features)
        self.layers = nn.ModuleList([CGCNet(self.full_dim if i == 0 else dnn_dim[i-1], dnn_dim[i], [], num_experts) for i in range(num_layers)])
        self.fc = nn.Sequential(nn.Linear(dnn_dim[-1], 1),nn.Sigmoid())

    
    def forward(self, x):
        x_sparse = self.embedding(x, self.sparse_features, squeeze_dim=True)
        x_dense = self.embedding(x, self.dense_features, squeeze_dim=True)
        x_main = torch.cat([x_sparse, x_dense], dim=1)
        output = x_main
        for layer in self.layers:
            output = layer(output)

        output = self.fc(output)
        output = output.squeeze(1)

        return output

class PEP(nn.Module):
    pass

class A1(nn.Module):
    def __init__(self, sparse_features, dense_features, mlp_params, domain_num):
        super(A1, self).__init__()
        self.domain_num = domain_num
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        self.sparse_dim = sum([fea.embed_dim for fea in sparse_features])
        self.dense_dim = sum([fea.embed_dim for fea in dense_features])
        self.full_dim = self.sparse_dim + self.dense_dim
        self.embedding = EmbeddingLayer(sparse_features+dense_features)
        self.main_net = MLP(self.full_dim, **mlp_params)
        self.lora_net = nn.Sequential(
            LORALinear(self.full_dim, 128),
            LORALinear(128, 128),
            LORALinear(128, 128),
        )
        self.fusion_net = LR(129, sigmoid=True)
    def forward(self,x):
        input_sparse = self.embedding(x, self.sparse_features, squeeze_dim=True)
        input_dense = self.embedding(x, self.dense_features, squeeze_dim=True)
        input_main = torch.cat([input_sparse, input_dense], dim=1)

        main_x = self.main_net(input_main)

        domain_idx = torch.ceil(input_dense[:,1]*6).unsqueeze(1)
        lora_dict = torch.cat([input_main, domain_idx], dim=1)
        lora_x = self.lora_net(lora_dict)

        out = torch.add(main_x, lora_x)
        output = self.fusion_net(out)
        output = output.squeeze(1)
        return output

class MMOE(nn.Module):
    '''
    CGC多层，PLE一层
    '''
    def __init__(self, sparse_features, dense_features, dnn_dim, num_experts):
        super(MMOE, self).__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        self.sparse_dim = sum([fea.embed_dim for fea in sparse_features])
        self.dense_dim = sum([fea.embed_dim for fea in dense_features])
        self.full_dim = self.sparse_dim + self.dense_dim
        self.embedding = EmbeddingLayer(sparse_features+dense_features)
        self.layers = CGCNet(self.full_dim, dnn_dim[-1], dnn_dim[:-1], num_experts)
        self.fc = nn.Sequential(nn.Linear(dnn_dim[-1], 1), nn.Sigmoid())

    def forward(self, x):
        x_sparse = self.embedding(x, self.sparse_features, squeeze_dim=True)
        x_dense = self.embedding(x, self.dense_features, squeeze_dim=True)
        x_main = torch.cat([x_sparse, x_dense], dim=1)
        output = self.layers(x_main)
        # print(f'output shape: {output.shape}')
        # exit(0)
        output = self.fc(output)
        output = output.squeeze(1)
        return output
