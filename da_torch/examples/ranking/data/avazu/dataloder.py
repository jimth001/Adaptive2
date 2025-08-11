import sys

sys.path.append("../../../..")

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from tqdm import tqdm
from torch_rechub.utils.data import DataGenerator
from torch_rechub.basic.features import DenseFeature, SparseFeature



def convert_numeric_feature(val):
    v = int(val)
    if v > 2:
        return int(np.log(v) ** 2)
    else:
        return v - 2


def get_avazu_data_dict(data_path):
    df_train = pd.read_csv(data_path + "/train.csv")
    df_val = pd.read_csv(data_path + "/valid.csv")
    df_test = pd.read_csv(data_path + "/test.csv")

    train_idx, val_idx = df_train.shape[0], df_train.shape[0] + df_val.shape[0]
    # train_idx = df_train.shape[0]+df_val.shape[0]
    print("train : val : test = %d %d %d" % (len(df_train), len(df_val), len(df_test)))
    data = pd.concat([df_train, df_val, df_test], axis=0)
    features = [f for f in data.columns.tolist() if f[0] == "f"]
    dense_features = features[:3]
    print(f'dense_features is {dense_features}')
    sparse_features = features[3:]
    print(f'sparse_features is {sparse_features}')
    data[sparse_features] = data[sparse_features].fillna("-996",)
    data[dense_features] = data[dense_features].fillna(0,)

    for feat in tqdm(
        dense_features
    ):  # discretize dense feature and as new sparse feature
        sparse_features.append(feat + "_cat")
        data[feat + "_cat"] = data[feat].apply(lambda x: convert_numeric_feature(x))
    print(f'data head is {data.head()}')
    sca = MinMaxScaler()  # scaler dense feature
    data[dense_features] = sca.fit_transform(data[dense_features])
    for feat in tqdm(sparse_features):  # encode sparse feature
        lbe = LabelEncoder()
        data[feat] = lbe.fit_transform(data[feat])
    dense_feas = [DenseFeature(feature_name) for feature_name in dense_features]
    sparse_feas = [
        SparseFeature(
            feature_name, vocab_size=data[feature_name].nunique(), embed_dim=16
        )
        for feature_name in features
    ]

    # y = data["label"]
    # del data["label"]
    # x = data
    print(f'sparse_feas is {sparse_feas}')
    # exit(0)
    torch.save(dense_feas, data_path+'/dense_feas.pth')
    torch.save(sparse_feas, data_path+'/sparse_feas.pth')
    print('dense_feas and sparse_feas saved')
    # exit(0)
    print(f'data shape: {data.shape},')
    torch.save(data, data_path+'/save_data.pth')
    print('data saved')
    exit(0)
    x_train, y_train = x[:train_idx], y[:train_idx]
    x_val, y_val = x[train_idx:val_idx], y[train_idx:val_idx]
    x_test, y_test = x[train_idx:], y[train_idx:]

    return (
        dense_feas,
        sparse_feas,
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,)

def save_data(data_path, save_path, batch_size):
    (
        dense_feas,
        sparse_feas,
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ) = get_avazu_data_dict(dataset_path)
    dg = DataGenerator(x_train, y_train)
    train_dataloader, val_dataloader, test_dataloader = dg.generate_dataloader(
        x_val=x_val, y_val=y_val, x_test=x_test, y_test=y_test, batch_size=batch_size
    )

    tk_train = train_dataloader
    tk_val = val_dataloader
    tk_test = test_dataloader

    train_save_full = None
    val_save_full = None
    test_save_full = None

    for i, (x_dict, y) in enumerate(tk_train):
        x_dict['label']=y
        save_dict = None
        for key, value in x_dict.items():
            x_dict[key] = value.unsqueeze(1)
            if save_dict is None:
                save_dict = x_dict[key]
            else:
                save_dict = torch.cat((save_dict, x_dict[key]), axis=1)
        train_save_full = save_dict if train_save_full is None else torch.cat((train_save_full, save_dict), axis=0)
    torch.save(train_save_full, save_path+'/train_dict_full.pth')
    print('train_dict_full size:', train_save_full.size())

    for i, (x_dict, y) in enumerate(tk_val):
        x_dict['label']=y
        save_dict = None
        for key, value in x_dict.items():
            x_dict[key] = value.unsqueeze(1)
            if save_dict is None:
                save_dict = x_dict[key]
            else:
                save_dict = torch.cat((save_dict, x_dict[key]), axis=1)
        val_save_full = save_dict if val_save_full is None else torch.cat((val_save_full, save_dict), axis=0)
    torch.save(val_save_full, save_path+'/val_dict_full.pth')
    print('val_dict_full size:', val_save_full.size())

    for i, (x_dict, y) in enumerate(tk_test):
        x_dict['label']=y
        save_dict = None
        for key, value in x_dict.items():
            x_dict[key] = value.unsqueeze(1)
            if save_dict is None:
                save_dict = x_dict[key]
            else:
                save_dict = torch.cat((save_dict, x_dict[key]), axis=1)
        test_save_full = save_dict if test_save_full is None else torch.cat((test_save_full, save_dict), axis=0)
    torch.save(test_save_full, save_path+'/test_dict_full.pth')
    print('test_dict_full size:', test_save_full.size())

if __name__ == '__main__':
    dataset_path = '/work/paper/da_2024/dataset/avazu'
    save_path = '/work/paper/da_2024/dataset/avazu'
    # dataset_path = './'
    # save_path = './'
    batch_size = 10
    save_data(dataset_path, save_path, batch_size)




    
