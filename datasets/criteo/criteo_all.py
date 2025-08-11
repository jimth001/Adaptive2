

# import pandas as pd
import numpy as np

import dask.dataframe as dd
from dask.ml.model_selection import train_test_split
from dask_ml.preprocessing import LabelEncoder, MinMaxScaler


# from sklearn.preprocessing import LabelEncoder, KBinsDiscretizer
# from sklearn.preprocessing import LabelEncoder, MinMaxScaler
# from sklearn.model_selection import train_test_split

def sparseFeature(feat, feat_num, embed_dim=4):
    """
    create dictionary for sparse feature
    :param feat: feature name
    :param feat_num: the total number of sparse features that do not repeat
    :param embed_dim: embedding dimension
    :return:
    """
    return {'feat_name': feat, 'feat_num': feat_num}


def denseFeature(feat):
    """
    create dictionary for dense feature
    :param feat: dense feature name
    :return:
    """
    return {'feat_name': feat}

def create_criteo_dataset(file, embed_dim=8, read_part=True, sample_num=100000, test_size=0.2):
    """
    a example about creating criteo dataset
    :param file: dataset's path
    :param embed_dim: the embedding dimension of sparse features
    :param read_part: whether to read part of it
    :param sample_num: the number of instances if read_part is True
    :param test_size: ratio of test dataset
    :return: feature columns, train, test
    """
    
    names = ['label', 'I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'I7', 'I8', 'I9', 'I10', 'I11',
            'I12', 'I13', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11',
            'C12', 'C13', 'C14', 'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21', 'C22',
            'C23', 'C24', 'C25', 'C26']
    


    if read_part:
        data_df = dd.read_csv(file, sep='\t', iterator=True, header=None,
                        names=names)
        data_df = data_df.get_chunk(sample_num)

    else:
        data_df = dd.read_csv(file, sep='\t', header=None, names=names, assume_missing=True)

    sparse_features = ['C' + str(i) for i in range(1, 27)]
    dense_features = ['I' + str(i) for i in range(1, 14)]
    features = dense_features + sparse_features

    # data_df = data_df.dropna(subset=['label'])
    data_df[sparse_features] = data_df[sparse_features].fillna('-1')
    data_df[dense_features] = data_df[dense_features].fillna(0)
    

    # Bin continuous data into intervals.
    # est = KBinsDiscretizer(n_bins=100, encode='ordinal', strategy='uniform')
    # data_df[dense_features] = est.fit_transform(data_df[dense_features])

    # Normalize dense features
    est = MinMaxScaler(feature_range=(0, 1))
    for feat in dense_features:
        data_df[feat] = data_df[feat].astype('int32')
    data_df[dense_features] = est.fit_transform(data_df[dense_features])

    # label encoding for sparse features
    for feat in sparse_features:
        le = LabelEncoder()
        data_df[feat] = le.fit_transform(data_df[feat])
        # data_df[feat] = data_df[feat].map(le.fit_transform)

    # ==============Feature Engineering===================

    # ====================================================
    max_values = [int(data_df[feat].max().compute()) + 1 for feat in features]
    feature_columns = [sparseFeature(feat, max_val) for feat, max_val in zip(features, max_values)]
    train, test = train_test_split(data_df, test_size=test_size)

    # 稍微过滤一下吧

    # 找一个文件写train_X, train_y, 再找一个文件写test_X, test_y
    # 格式：label=0;I_1=train_X[0][0];C_1=train_X[0][13]
    # 把feature.txt也写了，格式：class=feat_map[k][0]
    feature_map = {
    'I1': 'dense_user',
    'I2': 'dense_user',
    'I3': 'dense_user',
    'I4': 'dense_user',
    'I5': 'dense_user',
    'I6': 'dense_user',
    'I7': 'dense_user',
    'I8': 'dense_photo',
    'I9': 'dense_photo',
    'I10': 'dense_photo',
    'I11': 'dense_photo',
    'I12': 'dense_photo',
    'I13': 'dense_photo',
    'C1': 'user',
    'C2': 'user',
    'C3': 'user',
    'C4': 'user',
    'C5': 'user',
    'C6': 'user',
    'C7': 'user',
    'C8': 'user',
    'C9': 'user',
    'C10': 'user',
    'C11': 'user',
    'C12': 'user',
    'C13': 'user',
    'C14': 'photo',
    'C15': 'photo',
    'C16': 'photo',
    'C17': 'photo',
    'C18': 'photo',
    'C19': 'photo',
    'C20': 'photo',
    'C21': 'photo',
    'C22': 'photo',
    'C23': 'photo',
    'C24': 'photo',
    'C25': 'photo',
    'C26': 'photo',
}
    # table_size = {}
    with open('train_for_kai.txt', 'w') as fw, open('test_for_kai.txt', 'w') as ft, open('feature.txt', 'w') as ff:
        print('Start writing train_for_kai ...')
        
        for row in train.itertuples(index=False, name=None):
            feature_list = []
            feature_list.append(f'label={int(row[0])}')
            for j, feat in enumerate(dense_features):
                feature_list.append(f'{feat}={round(row[j+1],2)}')
            for j, feat in enumerate(sparse_features):
                feature_list.append(f'{feat}={int(row[j+14])}')
            output_line = ';'.join(feature_list)
            fw.write(output_line + '\n')
        print('Start writing test_for_kai ...')
        
        for row in test.itertuples(index=False, name=None):
            feature_list = []
            feature_list.append(f'label={int(row[0])}')
            for j, feat in enumerate(dense_features):
                feature_list.append(f'{feat}={round(row[j+1],2)}')
            for j, feat in enumerate(sparse_features):
                feature_list.append(f'{feat}={int(row[j+14])}')
            output_line = ';'.join(feature_list)
            ft.write(output_line + '\n')
        print('Start writing feature.txt ...')
        i=0
        for feat in feature_columns:
            
            if feat['feat_name'] in sparse_features:
                i+=1
                ff.write(f"class={feat['feat_name']},category={feature_map[feat['feat_name']]},size={feat['feat_num']},slot={i+1}\n")
            elif feat['feat_name'] in dense_features:
                ff.write(f"class={feat['feat_name']},category={feature_map[feat['feat_name']]},size=1\n")
            else: # 单独处理label
                ff.write(f"class={feat['feat_name']},category=dense_photo,size=1\n")
    print('Done.')
    # with open('train_for_kai.txt', 'w') as fw, open('test_for_kai.txt', 'w') as ft, open('feature.txt', 'w') as ff:
    #     print('Start writing train_for_kai ...')
    #     for i in range(len(train_y)):
    #         feature_list = []
    #         feature_list.append(f'label={train_y[i]}')
    #         for j, value in enumerate(train_X[i][:13], start=1):
    #             feature_list.append(f'I_{j}={value}')
    #             if f'I_{j}' not in table_size:
    #                 table_size[f'I_{j}'] = 1
    #         for j, value in enumerate(train_X[i][13:], start=1):
    #             feature_list.append(f'C_{j}={value}')
    #             if f'C_{j}' not in table_size:
    #                 table_size[f'C_{j}'] = value
    #             else:
    #                 table_size[f'C_{j}'] = max(table_size[f'C_{j}'], value)
    #         output_line = ';'.join(feature_list)
    #         fw.write(output_line + '\n')
    #     print('Start writing test_for_kai ...')
    #     for i in range(len(test_y)):
    #         feature_list = []
    #         feature_list.append(f'label={test_y[i]}')
    #         for j, value in enumerate(test_X[i][:13], start=1):
    #             feature_list.append(f'I_{j}={value}')
    #             if f'I_{j}' not in table_size:
    #                 table_size[f'I_{j}'] = 1
    #         for j, value in enumerate(test_X[i][13:], start=1):
    #             feature_list.append(f'C_{j}={value}')
    #             if f'C_{j}' not in table_size:
    #                 table_size[f'C_{j}'] = value
    #             else:a
    #                 table_size[f'C_{j}'] = max(table_size[f'C_{j}'], value)
    #         output_line = ';'.join(feature_list)
    #         ft.write(output_line + '\n')
    #     print('Start writing feature.txt ...')
    #     for i, (feature, value) in enumerate(table_size.items()):
    #         if feature.startswith('C'):
    #             ff.write(f"class={feature},category={feature_map[feature][0]},size={value},slot={i+1}\n")
    #         else:
    #             ff.write(f"class={feature},category={feature_map[feature][0]},size=1\n")
    # print('Done.')



    # return feature_columns, (train_X, train_y), (test_X, test_y)

if __name__ == "__main__":
    file = '/share/ad/guojiangwei/data_swx/train.txt'
    # file = './train.txt'
    embed_dim = 8
    read_part = False
    test_size = 0.2
    # feature_colums, train, test = 
    create_criteo_dataset(file=file, embed_dim=embed_dim, read_part=read_part, test_size=test_size)
    # print(feature_colums)
    # print(train[0].shape)
    # print(test)