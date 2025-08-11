import sys

sys.path.append("../../../..")

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from tqdm import tqdm
from torch_rechub.utils.data import DataGenerator
from torch_rechub.basic.features import DenseFeature, SparseFeature


sparse = torch.load('/home/lixiao/data3/swx/dataset/criteo/sparse_data.pth')
print(sparse)
exit(0)

def convert_numeric_feature(val):
    v = int(val)
    if v > 2:
        return int(np.log(v)**2)
    else:
        return v - 2

def get_criteo_data_dict(data_path):
    df_train = pd.read_csv(data_path + "/train.csv")
    df_val = pd.read_csv(data_path + "/valid.csv")
    df_test = pd.read_csv(data_path + "/test.csv")
    # train_idx, val_idx = df_train.shape[0], df_train.shape[0] + df_val.shape[0]
    print("data load finished")
    data = pd.concat([df_train, df_val, df_test], axis=0)
    print('begin to process data ...')
    # data = pd.read_csv(data_path + '/criteo_sample.csv')
    # print(data.head())
    # exit(0)
    dense_features = [f for f in data.columns.tolist() if f[0] == "I"]
    sparse_features = [f for f in data.columns.tolist() if f[0] == "C"]

    data[sparse_features] = data[sparse_features].fillna('0')
    data[dense_features] = data[dense_features].fillna(0)

    for feat in tqdm(dense_features):  #discretize dense feature and as new sparse feature
        sparse_features.append(feat + "_cat")
        data[feat + "_cat"] = data[feat].apply(lambda x: convert_numeric_feature(x))

    sca = MinMaxScaler()  #scaler dense feature
    data[dense_features] = sca.fit_transform(data[dense_features])

    for feat in tqdm(sparse_features):  #encode sparse feature
        lbe = LabelEncoder()
        data[feat] = lbe.fit_transform(data[feat])

    dense_feas = [DenseFeature(feature_name) for feature_name in dense_features]
    sparse_feas = [SparseFeature(feature_name, vocab_size=data[feature_name].nunique(), embed_dim=16) for feature_name in sparse_features]
    # save feature_name and vocab_size of sparse_feas 
    sparse_data = {}
    sparse_lst = []
    for feature in sparse_feas:
        sparse_data[feature.name] = feature.vocab_size
        # print(f'feature name is {feature.name}, vocab_size is {feature.vocab_size}')
        sparse_lst.append(feature.vocab_size)

    # torch.save(sparse_data, data_path + '/sparse_data.pth')
    # torch.save(sparse_lst, data_path + '/sparse_lst.pth')
    # print('sparse_data saved')

    # print(data.head())
    # torch.save(sparse_data, data_path + '/sparse_data.pth')
    # print(dense_feas, sparse_feas)
    # exit(0)
    # remove the header of data
    data = data.values
    data = data.astype(np.float32)
    # print(data[:2,:])
    # 查看data的大小
    print(data.shape)
    torch.save(data, data_path + '/full_data.pth', pickle_protocol=4)
    print('data saved')
    # print(data[:2,:])
    # print(type(data))

# get_criteo_data_dict(".")
get_criteo_data_dict("/home/lixiao/data3/swx/dataset/criteo")