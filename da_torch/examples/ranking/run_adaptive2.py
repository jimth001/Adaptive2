import sys

sys.path.append("../..")

import numpy as np
import pandas as pd
import torch
from torch_rechub.trainers import CosTrainer
from torch_rechub.models.ranking import da_lora, da_bias, da_fix, MMoE_FLAT, MMoE_ERECT, ADIN_T, PLE, PEP, DAPEP

from torch_rechub.utils.my_data import DataGenerator
from torch_rechub.utils.logger import print_log
from tqdm import tqdm

import time
import os

LOG_DIR = '../logs/'+time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
os.makedirs(LOG_DIR, exist_ok=True)

# def print_log(print_str, log_file):
#     print(print_str)
#     log_file.write('{}\n'.format(print_str))
#     log_file.flush()

def main(
    dataset, 
    model_name, 
    epoch, 
    learning_rate, 
    batch_size, 
    weight_decay, 
    device, 
    save_dir, 
    seed, 
    gpus, 
    commitment_cost, 
    detach_vqvae, 
    tau,
    model_conf):


    torch.manual_seed(seed)

    # print args info and write to log file
    print_log(f'dataset is {dataset}', log_file=LOG_DIR)
    # print_log(f'model_name is {model_name}', log_file=LOG_DIR)
    print_log(f'epoch is {epoch}', log_file=LOG_DIR)
    # print_log(f'learning_rate is {learning_rate}', log_file=LOG_DIR)
    print_log(f'batch_size is {batch_size}', log_file=LOG_DIR)
    # print_log(f'weight_decay is {weight_decay}', log_file=LOG_DIR)
    print_log(f'device is {device}', log_file=LOG_DIR)
    print_log(f'save_dir is {save_dir}', log_file=LOG_DIR)
    # print_log(f'seed is {seed}', log_file=LOG_DIR)
    # print_log(f'gpus is {gpus}', log_file=LOG_DIR)
    print_log(f'commitment_cost is {commitment_cost}', log_file=LOG_DIR)
    print_log(f'detach_vqvae is {detach_vqvae}', log_file=LOG_DIR)
    print_log(f'tau is {tau}', log_file=LOG_DIR)
    print_log(f'model_conf is {model_conf}', log_file=LOG_DIR)


    if dataset == 'avazu':
        # TODO 修改数据集路径
        data_path = '/home/lixiao/data3/swx/dataset/avazu/save_data.pth'
        dg = DataGenerator(data_path)
        train_dataloader, val_dataloader, test_dataloader = dg.generate_dataloader(
            split_ratio=[0.8, 0.1], batch_size=batch_size)
        
    elif dataset == 'criteo':
        # TODO 修改数据集路径
        data_path = '/home/lixiao/data3/swx/dataset/criteo/full_data.pth'
        dg = DataGenerator(data_path)
        train_dataloader, val_dataloader, test_dataloader = dg.generate_dataloader(
            split_ratio=[0.8, 0.1], batch_size=batch_size)

        

    # switch to different models
    loss_mode = True
    if dataset == 'avazu':
        # TODO 修改sparse_features来源路径，sparse_features是一个list，每个元素是这个sparse feature的size
        sparse_features = torch.load('/home/lixiao/data3/swx/dataset/avazu/emb_lst.pth')
        sparse_features = sparse_features[3:] + sparse_features[:3]
        
        # emb_dim = 16
        emb_dim = 32
        feature_dims = len(sparse_features) * emb_dim + 3
        print(f'in avazu, feature_dims is {feature_dims}')
    elif dataset == 'criteo':
        # TODO 修改sparse_features来源路径，sparse_features是一个list，每个元素是这个sparse feature的size
        sparse_features = torch.load('/home/lixiao/data3/swx/dataset/criteo/sparse_lst.pth')
        # emb_dim = 16
        emb_dim = 32
        feature_dims = len(sparse_features) * emb_dim + 13

    print_log(f'in dataset [{dataset}], sparse_features is {sparse_features}', log_file=LOG_DIR)
    # exit(0)


    if model_name == 'da_lora':
        # 此处 da_lora是mlp模型

        model = da_lora(
                    feature_dims=feature_dims, 
                    sparse_features=sparse_features,
                    # mlp_params={"dims": [256,126,64], "dropout": 0, "activation": "relu"},
                    dataset=dataset,
                    **model_conf
                    )

    elif model_name == 'da_bias':
        # 此处 da_bias是a2模型
        model = da_bias(
                    feature_dims=feature_dims, 
                    sparse_features=sparse_features,
                    detach_vqvae=detach_vqvae,
                    commitment_cost=commitment_cost,
                    tau=tau,
                    dataset=dataset,
                    **model_conf
                    )
        loss_mode = False

    elif model_name == 'mmoe_flat':
        # mmoe_flat是中间有连接的mmoe模型

        model = MMoE_FLAT(
                    feature_dims=feature_dims,
                    sparse_features=sparse_features,
                    dataset=dataset,
                    **model_conf
                    )

    elif model_name == 'mmoe_erect':
        # mmoe_erect是中间无连接的mmoe模型

        model = MMoE_ERECT(
                    feature_dims=feature_dims,
                    sparse_features=sparse_features,
                    dataset=dataset, 
                    **model_conf
                    )
    
    elif model_name == 'da_fix':
        # da_fix是a1模型
        
        model = da_fix(
                    feature_dims=feature_dims, 
                    sparse_features=sparse_features,
                    dataset=dataset,
                    **model_conf
                    )
    
    elif model_name == 'adin_t':
        # adin_t是原始的adin模型

        model = ADIN_T(
                    feature_dims=feature_dims,
                    sparse_features=sparse_features,
                    dataset=dataset,
                    **model_conf
                    )
    
    elif model_name == 'ple':
        # ple是添加了gate的adin模型，把不同domain视为不同任务
        model = PLE(
                    feature_dims=feature_dims,
                    sparse_features=sparse_features,
                    dataset=dataset,
                    **model_conf
                    )
                    
    elif model_name == 'pep':
        # pep是pep模型
        model = PEP(
                    feature_dims=feature_dims,
                    sparse_features=sparse_features,
                    dataset=dataset,
                    **model_conf
                    )
            
    elif model_name == 'dapep':
        # dapep是中间有连接的a2模型
        model = DAPEP(
                    feature_dims=feature_dims,
                    sparse_features=sparse_features,
                    dataset=dataset,
                    **model_conf
                    )
        loss_mode = False

    else:
        raise ValueError(f'{model_name} is not implemented')
    
    trainer = CosTrainer(
        model=model,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={'lr': learning_rate, 'weight_decay': weight_decay},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={'step_size': 1, 'gamma': 0.5},
        n_epoch=epoch,
        earlystop_patience=10,
        device=device,
        gpus=gpus,
        loss_mode=loss_mode,
        model_path=save_dir,
        model_name=model_name,
        dataset=dataset,
    )
    trainer.fit(train_dataloader, val_dataloader)
    auc = trainer.evaluate(trainer.model, test_dataloader)
    print_log(f'test auc: {auc}', log_file=LOG_DIR)
    print_log(f"FLOPs: {trainer.flops / 1e9:.2f} GFLOPs, Params: {trainer.params / 1e6:.2f} M", log_file=LOG_DIR)
    print_log(f'logloss: {trainer.logloss}', log_file=LOG_DIR)
    print_log('**********************************', log_file=LOG_DIR)
    

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='avazu')
    parser.add_argument('--model_name', default='da_lora')
    parser.add_argument('--epoch', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--save_dir', default='/home/lixiao/data3/swx/logs/adaptative2/')
    parser.add_argument('--seed', type=int, default=2022)
    parser.add_argument('--gpus', type=int, nargs='+', default=[])
    parser.add_argument('--commitment_cost', type=float, default=0.25)
    parser.add_argument('--detach_vqvae', type=str, default='True')
    parser.add_argument('--tau', type=float, default=1)

    args = parser.parse_args()
    args.detach_vqvae = True if args.detach_vqvae == 'True' else False

    args.save_dir = LOG_DIR
    # model_conf = {}

    # print(f'args.model_name is {args.model_name}')
    # print(f'args.dataset is {args.dataset}')
    # # print(f'args.gpus is {args.gpus}')
    # print(f'args.epoch is {args.epoch}')
    # print(f'args.commitment_cost is {args.commitment_cost}')
    # print(f'args.detach_vqvae is {args.detach_vqvae}')
    # print(f'args.tau is {args.tau}')

    # main(
    #     args.dataset,
    #     args.model_name,
    #     args.epoch,
    #     args.learning_rate,
    #     args.batch_size,
    #     args.weight_decay,
    #     args.device,
    #     args.save_dir,
    #     args.seed,
    #     args.gpus,
    #     args.commitment_cost,
    #     args.detach_vqvae,
    #     args.tau,
    # )

    
    
    dataset = 'avazu'
    print_log(f'Run on dataset {dataset} ...', log_file=LOG_DIR)
    model_conf = {
        'da_lora': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu"},
        },
        'da_bias': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'bias_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'encoder_params': {"dims":[32,16], "dropout":0, "activation":"relu", "output_layer":False}, 
            'decoder_params': {"dims":[32,16], "dropout":0, "activation":"relu", "output_layer":False},
            'embedding_dim': 16, 
            'num_embeddings': 8,
        },
        'mmoe_flat': {
            'dnn_dim': [512,256,128],
            'num_experts': 4,
            'num_layers': 3,
        },
        'mmoe_erect': {
            'dnn_dim': [512,256,128],
            'num_experts': 4,
        },
        'da_fix': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'bias_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain': 'banner_pos',
        },
        'adin_t': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain_num': 10,
        },
        'ple': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain_num': 10,
        },
        'pep': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain_num': 10,
        },
        'dapep': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'encoder_params': {"dims":[32,16], "dropout":0, "activation":"relu", "output_layer":False}, 
            'decoder_params': {"dims":[32,16], "dropout":0, "activation":"relu", "output_layer":False},
            'embedding_dim': 16, 
            'num_embeddings': 8,
        }
    }
    for model_name in model_conf.keys():
        print_log(f'start training {model_name}', log_file=LOG_DIR)
        main(
            dataset,
            model_name,
            args.epoch,
            args.learning_rate,
            args.batch_size,
            args.weight_decay,
            args.device,
            args.save_dir,
            args.seed,
            args.gpus,
            args.commitment_cost,
            args.detach_vqvae,
            args.tau,
            model_conf[model_name],
        )

    dataset = 'criteo'
    print_log(f'Run on dataset {dataset} ...', log_file=LOG_DIR)
    model_conf = {
        'da_lora': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu"},
        },
        'da_bias': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'bias_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'encoder_params': {"dims":[64,32], "dropout":0, "activation":"relu", "output_layer":False}, 
            'decoder_params': {"dims":[64,32], "dropout":0, "activation":"relu", "output_layer":False},
            'embedding_dim': 32, 
            'num_embeddings': 16,
        },
        'mmoe_flat': {
            'dnn_dim': [512, 256, 128],
            'num_experts': 4,
            'num_layers': 3,
        },
        'mmoe_erect': {
            'dnn_dim': [512, 256, 128],
            'num_experts': 4,
        },
        'da_fix': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'bias_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain': 'banner_pos',
        },
        'adin_t': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain_num': 10,
        },
        'ple': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain_num': 10,
        },
        'pep': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'domain_num': 10,
        },
        'dapep': {
            'mlp_params': {"dims": [512,256,128], "dropout": 0, "activation": "relu", "output_layer":False},
            'encoder_params': {"dims":[64,32], "dropout":0, "activation":"relu", "output_layer":False}, 
            'decoder_params': {"dims":[64,32], "dropout":0, "activation":"relu", "output_layer":False},
            'embedding_dim': 32, 
            'num_embeddings': 16,
        }
    }
    for model_name in model_conf.keys():
        print_log(f'start training {model_name}...', log_file=LOG_DIR)
        main(
            dataset,
            model_name,
            args.epoch,
            args.learning_rate,
            args.batch_size,
            args.weight_decay,
            args.device,
            args.save_dir,
            args.seed,
            args.gpus,
            args.commitment_cost,
            args.detach_vqvae,
            args.tau,
            model_conf[model_name],
        )



