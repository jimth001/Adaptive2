"""
Author: sunwenxuan
"""

import torch
from ...basic.layers import MLP, LR
from torch import nn
from torch.nn import Parameter, init
import torch.nn.functional as F

import logging

import torch.autograd

torch.autograd.set_detect_anomaly(True)


class EmbeddingLayer(nn.Module):
    '''
    get all embbedings
    input:[batch_size, num_features]
    output: sparse [batch_size, num_features * embed_dim]
    output: dense [batch_size, num_features]
    '''
    def __init__(self, sparse_features, dataset='avazu', feature_dims=32):
        # TODO embedding部分维度修改请用参数实现，调用时记得传入
        super(EmbeddingLayer, self).__init__()
        self.features = sparse_features
        self.dataset = dataset
        # print(f'when embedding, dataset is {dataset}')
        if dataset == 'avazu':
            self.dense_fea_idx = [0,1,2]
            self.sparse_fea_idx = list(range(0, 22))
            self.sparse_fea_embed = nn.ModuleList([nn.Embedding(sparse_features[i], feature_dims) for i in self.sparse_fea_idx])
            self.sparse_max_idx = [0 for i in range(22)]
        elif dataset == 'criteo':
            self.dense_fea_idx = list(range(0,13))
            self.sparse_fea_idx = list(range(len(sparse_features)))
            # print(f'dataset {dataset} has {len(sparse_features)} sparse features')
            self.sparse_fea_embed = nn.ModuleList([nn.Embedding(sparse_features[i]+1, feature_dims) for i in self.sparse_fea_idx])
            self.sparse_max_idx = [0] * 40
        else:
            raise ValueError(f'model name {dataset} is unsupported!')


    def forward(self,x):
        # if self.dataset == 'avazu':
        #     dense_emb = x[:, :3]
        #     sparse_x = x[:, 3:]
        # elif self.dataset == 'criteo':
        dense_emb = x[:,:self.dense_fea_idx[-1]+1]
        sparse_x = x[:,self.dense_fea_idx[-1]+1:]
       
        self.sparse_fea_embed = self.sparse_fea_embed.to(sparse_x.device)
        for i in self.sparse_fea_idx:
            max_idx = sparse_x[:,i].max().item()
            # print(f'sparse feature {i} max index is {max_idx}')
            # continue
            self.sparse_max_idx[i] = max_idx
            if max_idx > self.features[i]:
                raise ValueError(f'index {max_idx} is out of range, the max index of feature {i} is {self.features[i]}')
        # exit(0)
        # print(f'sparse_max_idx is {self.sparse_max_idx}')
        # exit(0)
        sparse_emb = [self.sparse_fea_embed[i](sparse_x[:,i].int()) for i in range(len(self.sparse_fea_idx))]
        # flatten sparse_emb
        sparse_emb = torch.cat(sparse_emb, dim=1) # [batch_size, num_features * embed_dim]

        full_emb = torch.cat([dense_emb, sparse_emb], dim=1)
        return full_emb

class VQLayer(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, commitment_cost=0.25):
        super(VQLayer, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, z):
        distances = torch.sum((z.unsqueeze(1) - self.embedding.weight.unsqueeze(0))**2, dim=2)

        z_q_idx = torch.argmin(distances, dim=1)

        z_q = self.embedding(z_q_idx)

        z_q = z.detach() + (z_q - z.detach())
        # print(f'z_q shape is {z_q.shape}, z shape is {z.shape}')
        # exit(0)

        e_latent_loss = F.mse_loss(z_q.detach(), z)
        q_latent_loss = F.mse_loss(z_q, z.detach())
        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss

        return z_q, z_q_idx, vq_loss

class VQLayer_soft(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, commitment_cost=0.25, tau=1):
        super(VQLayer_soft, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.tau = tau

    def forward(self, z):
        # compute cosine similarity
        sim = F.cosine_similarity(z.unsqueeze(1), self.embedding.weight.unsqueeze(0), dim=2) # [batch_size, num_embeddings]

        sim = sim * self.tau
        prob = F.softmax(sim,dim=1)
        z_q = torch.matmul(prob, self.embedding.weight)
        # prob = sim
        _, indices = prob.max(dim=1)
        # z_q = self.embedding(indices)


        z_q = z.detach() + (z_q-z.detach())

        # e_latent_loss = F.mse_loss(z_q.detach(), z)
        # q_latent_loss = F.mse_loss(z_q, z.detach())

        e_latent_loss = 1-F.cosine_similarity(z_q.detach(), z, dim=1).mean()
        q_latent_loss = 1-F.cosine_similarity(z_q, z.detach(), dim=1).mean()

        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss

        return z_q, indices, vq_loss

class VQVAE(nn.Module):
    def __init__(self, input_dim, encoder_params, decoder_params, embedding_dim=64, num_embeddings=16, commitment_cost=0.25, tau=1):
        super(VQVAE, self).__init__()
        self.encoder = MLP(input_dim, **encoder_params)
        self.decoder = MLP(embedding_dim, **decoder_params)
        self.vq = VQLayer(embedding_dim, num_embeddings, commitment_cost)
        # self.vq = VQLayer_soft(embedding_dim, num_embeddings, commitment_cost,tau)

    def forward(self, x):
        z = self.encoder(x)
        # print(f'in VQVAE, z shape is {z.shape}')
        z_q, z_q_idx, vq_loss = self.vq(z)
        x_hat = self.decoder(z_q)
        return x_hat, z_q_idx, vq_loss

class da(nn.Module):
    def __init__(self, in_features, out_features, dims=None, num_groups=16, hidden_size=16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.hidden_size = hidden_size

        self.w = Parameter(torch.Tensor(num_groups, in_features, out_features))

        self.active = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self,x):
        x_input = x[:,:-1]
        idx = x[:,-1].long()
        w_full = torch.gather(self.w, 0 , idx[:, None, None].expand(-1, self.in_features, self.out_features))
        x_input = x_input.unsqueeze(1)
        output = torch.matmul(x_input, w_full).squeeze(1) # [batch_size, out_features]
        output = self.active(output)
        # output = self.dropout(output)
        idx = idx.float().unsqueeze(1)
        output = torch.cat([output, idx], dim=1)
        return output

class da_bias(nn.Module):
    def __init__(self, feature_dims, sparse_features, 
                mlp_params={"dims": [256,256,256], "dropout": 0, "activation": "relu", "output_layer":False},
                bias_params={"dims": [256,256,256], "dropout": 0, "activation": "relu", "output_layer":False},
                # mlp_params={"dims": [512,512,512], "dropout": 0.2, "activation": "relu", "output_layer":False},
                # bias_params={"dims": [512,512,512], "dropout": 0, "activation": "relu", "output_layer":False},
                encoder_params={"dims":[32,16], "dropout":0, "activation":"relu", "output_layer":False}, 
                decoder_params={"dims":[32,16], "dropout":0, "activation":"relu", "output_layer":False},
                embedding_dim=16, num_embeddings=8, detach_vqvae=True, commitment_cost=0.25, tau=1, dataset='avazu'):
        super(da_bias, self).__init__()
        self.detach_vqvae = detach_vqvae
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        decoder_params['dims']  = decoder_params['dims'] + [feature_dims]
        self.vqvae = VQVAE(input_dim=feature_dims, encoder_params=encoder_params, decoder_params=decoder_params, embedding_dim=embedding_dim, num_embeddings=num_embeddings, commitment_cost=commitment_cost, tau=tau)
        self.main_net=MLP(feature_dims, **mlp_params)
        self.bias_net=nn.Sequential(
            da(feature_dims, bias_params['dims'][0]),
            da(bias_params['dims'][0], bias_params['dims'][1]),
            da(bias_params['dims'][1], bias_params['dims'][2]),
        )
        self.extend = nn.Linear(bias_params['dims'][-1], mlp_params['dims'][-1])
        self.fusion_net = LR(mlp_params['dims'][-1], sigmoid=True)

    def forward(self, x):
        x = self.embedding(x)
        main_output = self.main_net(x)
        if self.detach_vqvae:
            x_vqvae = x.detach()
        else:
            x_vqvae = x
        x_hat, z_q_idx, vq_loss = self.vqvae(x_vqvae)
        domain_num = z_q_idx.unique().shape[0]
        # print(f'in vqvae, domain_num is {domain_num}')
        recon_loss = F.mse_loss(x_hat, x)
        vqvae_loss = recon_loss + vq_loss
        z_q_idx = z_q_idx.float().unsqueeze(1)
        x_bias = torch.cat([x, z_q_idx], dim=1)
        bias_output = self.bias_net(x_bias)
        bias_output = bias_output[:,:-1]
        if bias_output.shape[1] != main_output.shape[1]:
            bias_output = self.extend(bias_output)
        output = torch.add(main_output, bias_output)
        output = self.fusion_net(output)
        # output = torch.sigmoid(output)
        output = output.squeeze(1)
        return output, vqvae_loss, domain_num

class da_fix(nn.Module): 
    def __init__(self, feature_dims, sparse_features,
                 mlp_params={"dims": [256,256,256], "dropout": 0.2, "activation": "relu"},
                 bias_params={"dims": [256,256,256], "dropout": 0, "activation": "relu"},
                 dataset='avazu',
                 num_groups=10,
                 domain='banner_pos'
                 ):
        super(da_fix, self).__init__()
        self.dataset = dataset
        self.domain = domain
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        self.main_net=MLP(feature_dims, **mlp_params)
        self.bias_net=nn.Sequential(
            da(feature_dims, bias_params['dims'][0],num_groups=num_groups),
            da(bias_params['dims'][0], bias_params['dims'][1], num_groups=num_groups),
            da(bias_params['dims'][1], bias_params['dims'][2], num_groups=num_groups),
        )
        self.extend = nn.Linear(bias_params['dims'][-1], mlp_params['dims'][-1])
        self.fusion_net = LR(mlp_params['dims'][-1], sigmoid=True)

    def forward(self, x):
        if self.dataset == 'avazu':
            idx = x[:,-2]
        elif self.dataset == 'criteo':
            if self.domain == 'banner_pos':
                idx = x[:,21]

            elif self.domain == 'site_id':
                idx = x[:, 29]
            else:
                raise ValueError(f'domain {self.domain} in {self.dataset} is not supported!')
        # print(f'unique idx is {idx.unique()}')
        # exit(0)
        x = self.embedding(x)
        main_output = self.main_net(x)
        x_bias = x
        
        x_bias = torch.cat([x_bias, idx.unsqueeze(1)], dim=1)
        bias_output = self.bias_net(x_bias)
        bias_output = bias_output[:,:-1]
        if bias_output.shape[1] != main_output.shape[1]:
            bias_output = self.extend(bias_output)
        output = torch.add(main_output, bias_output)
        output = self.fusion_net(output)
        output = output.squeeze(1)
        return output

class da_lora(nn.Module):
    def __init__(self, feature_dims, mlp_params, sparse_features, dataset):
        super(da_lora, self).__init__()
        
        # self.commitment_cost = commitment_cost
        # self.detach_vqvae = detach_vqvae

        self.embedding = EmbeddingLayer(sparse_features, dataset, )

        # self.vqvae = VQVAE(input_dim=16, encoder_params=[64, 64], decoder_params=[64, 64], embedding_dim=64, num_embeddings=16, commitment_cost=0.25)

        self.main_net=MLP(feature_dims, **mlp_params)
        
    def forward(self, x):
        # print(f'recieve x from device {x.device}')
        x = self.embedding(x)
        y = self.main_net(x)
        y = torch.sigmoid(y)
        y = y.squeeze(1)
        return y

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

class MMoE_FLAT(nn.Module):
    '''
    功能：
    多个CGCNet的组合,为了保证计算量，每个CGC仅为一层mlp
    '''
    def __init__(self, feature_dims, sparse_features, 
                dnn_dim, 
                num_experts, 
                num_layers,
                dataset):
        super(MMoE_FLAT, self).__init__()
        self.full_dim = feature_dims
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        self.layers = nn.ModuleList([CGCNet(self.full_dim if i == 0 else dnn_dim[i-1], dnn_dim[i], [], num_experts) for i in range(num_layers)])
        self.fc = LR(dnn_dim[-1], sigmoid=True)

    
    def forward(self, x):
        x = self.embedding(x)
        x_main = x
        output = x_main
        for layer in self.layers:
            output = layer(output)

        output = self.fc(output)
        output = output.squeeze(1)

        return output

class MMoE_ERECT(nn.Module):
    def __init__(self, feature_dims, sparse_features, 
                dnn_dim, 
                num_experts,
                dataset):
        super(MMoE_ERECT, self).__init__()
        self.full_dim = feature_dims
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        self.layers = CGCNet(self.full_dim, dnn_dim[-1], dnn_dim[:-1], num_experts)
        self.fc = LR(dnn_dim[-1], sigmoid=True)

    def forward(self,x):
        x = self.embedding(x)
        output = self.layers(x)
        output = self.fc(output)
        output = output.squeeze(1)
        return output

class ADIN_T(nn.Module):
    def __init__(self,feature_dims,sparse_features,
                mlp_params={"dims": [256,256,256], "dropout": 0.2, "activation": "relu", "output_layer":False},
                domain_num=10,
                dataset='avazu'):
        super(ADIN_T, self).__init__()
        # self.full_dim = feature_dims
        self.dataset = dataset
        self.domain_num = domain_num
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        self.main_net = MLP(feature_dims, **mlp_params)
        self.adin_net = nn.ModuleList([MLP(feature_dims, **mlp_params) for _ in range(domain_num)])
        self.fc = LR(mlp_params['dims'][-1], sigmoid=True)

    def forward(self,x):
        x_input = self.embedding(x)
        main_output = self.main_net(x_input)
        if self.dataset == 'avazu':
            domain_idx = x[:,-2].int()
        elif self.dataset == 'criteo':
            domain_idx = x[:,21].int()
            # domain_idx = x[:, 29].int()

        # print(f'domain_idx unique is {domain_idx.unique()}')
        # exit(0)
        # adin_output = [adin(x) for adin in self.adin_net]
        # output = torch.cat([main_output] + adin_output, dim=1)

        update_output = torch.zeros_like(main_output)
        for i in range(self.domain_num):
            mask = (domain_idx == i)
            if mask.sum() > 5:
                adin_output = self.adin_net[i](x_input[mask])
                update_output[mask] = main_output[mask] + adin_output
                # main_output[mask] = main_output[mask] + adin_output
            else:
                update_output[mask] = main_output[mask]

        # output = self.fc(main_output)
        output = self.fc(update_output)
        output = output.squeeze(1)
        return output

class PLE(nn.Module):
    def __init__(self,feature_dims,sparse_features,
                mlp_params={"dims": [256,128,64], "dropout": 0.2, "activation": "relu", "output_layer":False},
                domain_num=10,
                dataset='avazu'):
        super(PLE, self).__init__()
        # self.full_dim = feature_dims
        self.dataset = dataset
        self.domain_num = domain_num
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        self.main_net = MLP(feature_dims, **mlp_params)
        self.adin_net = nn.ModuleList([MLP(feature_dims, **mlp_params) for _ in range(domain_num)])
        self.fc = LR(mlp_params['dims'][-1], sigmoid=True)

        self.gate = nn.Sequential(nn.Linear(feature_dims,64),nn.ReLU(),nn.Linear(64,domain_num),nn.Softmax(dim=-1))

    def forward(self,x):
        x = self.embedding(x)
        main_output = self.main_net(x)
        if self.dataset == 'avazu':
            domain_idx = x[:,-2].int()
        elif self.dataset == 'criteo':
            # 3 domains
            domain_idx = x[:,21].int()
            # 10 domains
            # domain_idx = x[:, 29].int()

        # adin_output = [adin(x) for adin in self.adin_net]
        # print(f'adin_output shape is {adin_output[0].shape}')
        gate_output = self.gate(x)
        # print(f'gate_output shape is {gate_output.shape}')
        # output = main_output
        # print(f'main_output shape is {main_output.shape}')
        # exit(0)
        update_output = torch.zeros_like(main_output)
        for i in range(self.domain_num):
            mask = (domain_idx == i)
            if mask.sum() > 5:
                # output[mask] += gate_output[i] * adin_output[i]
                # output[mask] += gate_output[mask][:,i:i+1] * self.adin_net[i](x[mask])
                update_output[mask] = main_output[mask] + gate_output[mask][:,i:i+1] * self.adin_net[i](x[mask])
            else:
                update_output[mask] = main_output[mask]

        output = self.fc(update_output)
        output = output.squeeze(1)
        return output

class pep_network(nn.Module):
    def __init__(self, dims=None, num_groups=16):
        '''
        dims: [in_features] + [256,256,256]
        '''
        super(pep_network, self).__init__()
        self.num_groups = num_groups
        self.dims = dims
        self.w_lst = [nn.Parameter(torch.Tensor(num_groups, dims[i], dims[i+1])) for i, _ in enumerate(dims[:-1])]
        self.main_net = nn.ModuleList([nn.Linear(dims[i], dims[i+1]) for i, _ in enumerate(dims[:-1])])
        self.norm = nn.ModuleList([nn.LayerNorm(dims[i+1]) for i, _ in enumerate(dims[:-1])])
        self.active = nn.ReLU()


    def forward(self, x):
        x_input = x[:,:-1]
        idx = x[:,-1].long()
        idx = idx - idx.min()

        output = x_input


        # add main output and spec output every layer
        for i in range(len(self.main_net)):
            # compute main output
            main_output = self.main_net[i](output)
            main_output = self.norm[i](main_output)
            # print(f'main_output[{i}] shape is {main_output.shape}')
            # main_output = self.active(main_output)

            # compute spec output
            if self.w_lst[i].device != x_input.device:
                self.w_lst[i] = self.w_lst[i].to(x_input.device)

            w = torch.gather(self.w_lst[i], 0, idx[:, None, None].expand(-1, self.w_lst[i].shape[-2], self.w_lst[i].shape[-1]))

            spec_input = output.unsqueeze(1)
            spec_output = torch.matmul(spec_input, w).squeeze(1)
            # spec_output = self.active(spec_output)

            # add main and spec
            output = main_output + spec_output
            
            # active
            output = self.active(output)

        return output

class PEP(nn.Module):
    def __init__(self,feature_dims,sparse_features,
                mlp_params={"dims": [256,256,256], "dropout": 0.2, "activation": "relu", "output_layer":False},
                domain_num=10,
                dataset='avazu'):
        super(PEP, self).__init__()
        # self.full_dim = feature_dims
        self.dataset = dataset
        self.domain_num = domain_num
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        self.dims = [feature_dims] + mlp_params['dims']
        self.pep_net = pep_network(dims=self.dims, num_groups=domain_num)
        self.fc = LR(self.dims[-1], sigmoid=True)

    def forward(self,x):
        x = self.embedding(x)
        if self.dataset == 'avazu':
            idx = x[:,-2]
        elif self.dataset == 'criteo':
            idx = x[:,21]
            # idx = x[:, 29]
        x = torch.cat([x, idx.unsqueeze(1)], dim=1)

        output = self.pep_net(x)
        output = self.fc(output)
        output = output.squeeze(1)
        return output

class DAPEP(nn.Module):
    def __init__(self,feature_dims,sparse_features,
                mlp_params={"dims": [256,256,256], "dropout": 0 , "activation": "relu", "output_layer":False},
                encoder_params={"dims":[64,32], "dropout":0, "activation":"relu", "output_layer":False}, 
                decoder_params={"dims":[64,32], "dropout":0, "activation":"relu", "output_layer":False},
                embedding_dim=32, num_embeddings=8, detach_vqvae=True, commitment_cost=0.25, tau=1,
                dataset='avazu'):
        super(DAPEP, self).__init__()
        # self.full_dim = feature_dims
        self.dataset = dataset
        decoder_params['dims']  = decoder_params['dims'] + [feature_dims]
        self.embedding = EmbeddingLayer(sparse_features, dataset)
        self.dims = [feature_dims] + mlp_params['dims']
        self.pep_net = pep_network(dims=self.dims, num_groups=num_embeddings)
        self.fc = LR(self.dims[-1], sigmoid=True)
        self.detach_vqvae = detach_vqvae
        self.vqvae = VQVAE(input_dim=feature_dims, encoder_params=encoder_params, decoder_params=decoder_params, embedding_dim=embedding_dim, num_embeddings=num_embeddings, commitment_cost=commitment_cost)

    def forward(self,x):
        x = self.embedding(x)

        if self.detach_vqvae:
            x_vqvae = x.detach()
        else:
            x_vqvae = x

        x_hat, z_q_idx, vq_loss = self.vqvae(x_vqvae)
        domain_num = z_q_idx.unique().shape[0]
        recon_loss = F.mse_loss(x_hat, x)
        vqvae_loss = recon_loss + vq_loss

        z_q_idx = z_q_idx.float().unsqueeze(1)
        x = torch.cat([x, z_q_idx], dim=1)

        output = self.pep_net(x)
        

        output = self.fc(output)
        output = output.squeeze(1)
        return output, vqvae_loss, domain_num

    