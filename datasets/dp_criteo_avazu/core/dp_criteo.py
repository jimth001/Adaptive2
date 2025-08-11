#! /usr/bin/env python
#coding=utf-8
import sys
import  keras
sys.path.append("..")

import tensorflow as tf
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from common.common import *
from deepctr.inputs import  SparseFeat, DenseFeat,get_fixlen_feature_names

names=['label','I1','I2','I3','I4','I5','I6','I7','I8','I9','I10','I11','I12','I13','C1','C2','C3','C4','C5','C6','C7','C8','C9','C10','C11','C12','C13','C14','C15','C16','C17','C18','C19','C20','C21','C22','C23','C24','C25','C26']
target = 'label'

def load_data(paths, with_title=False):
    df_list = []
    for path in paths:
        if with_title:
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(path, header=None, sep="\t",names=names)
        df_list.append(df)
    if len(df_list)==1:
        df =  df_list[0]
    else:
        df = pd.concat(df_list)

    return df

def output_dataset_my(df_x, df_y, col_defs, path):
    mk_path(path)
    fw =  smart_file(path, "wb")
    for i in range(len(df_y)):
        v_list=[]
        offset=1
        for c in range(len(df_x)):
            cf=col_defs[c]
            if cf.name.startswith("I"):
                index=offset
                v = df_x[c].values[i]
            else:
                index=offset+int(df_x[c].values[i])
                v=1
            v_list.append("%s:%s" % (index,n_f(v)))
            offset+=col_defs[c].dimension
        svm_sample="%s\t%s" % (df_y[i][0], " ".join(v_list))
        # print("svm_sample", svm_sample)
        fw.write(svm_sample+"\n")

    fw.close()

def output_dataset_fmt(df_x, df_y, path):
    mk_path(path)
    fw =  smart_file(path, "wb")
    for i in range(len(df_y)):
        v_list=[]
        for c in range(len(df_x)):
            v = df_x[c].values[i]
            v_list.append(n_f(v))
        svm_sample="%s\t%s" % (df_y[i][0], "\t".join(v_list))
        fw.write(svm_sample+"\n")
    fw.close()

#*********************
# data preprocess:
#*********************

cont_min_ = [0, -3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
cont_max_ = [5775, 257675, 65535, 969, 23159456, 431037, 56311, 6047, 29019, 46, 231, 4008, 7393]

def run_dp(path, val_split, freq_th=10, th_spec="-1", test_split=0.1):

    data=load_data([path], path.endswith("criteo_sample.txt") )
    info("{get_dataset}*********************trainning with:%s freq_th:%s th_spec:%s val_split=%s test_split=%s " % (
                                                                    path, freq_th,th_spec,val_split,test_split) )

    sparse_features = ['C' + str(i) for i in range(1, 27)]
    dense_features = ['I' + str(i) for i in range(1, 14)]

    data[sparse_features] = data[sparse_features].fillna('-1', )
    data[dense_features] = data[dense_features].fillna(0, )

    if freq_th>0:
        for feat in sparse_features:
            freqs={}
            col = data[feat].as_matrix()

            for i,v in enumerate(col):
                if v in freqs:
                    freqs[v]+=1
                else:
                    freqs[v]=1

            for i,v in enumerate(col):
                freq = freqs[v]
                if freq<freq_th:
                    col[i]=th_spec
            data[feat]=pd.Series(col)
        path="%s_fth%s" %(path, freq_th)

    # 1.Label Encoding for sparse features,and do simple Transformation for dense features
    pre_param_path="%s.pre_param_th%s_%s.txt" % (path, freq_th,th_spec)
    with open(pre_param_path ,"w") as f:
        f.write("# data preprocess params.\n")
    for feat in sparse_features:
        lbe = LabelEncoder()
        data[feat] = lbe.fit_transform(data[feat])

        for m, c in enumerate(lbe.classes_):
            append(pre_param_path, "LabelEncoder.dict name=%s class_[%s]=%s\n" % (feat, m, lbe.classes_[m]))

    mms = MinMaxScaler(feature_range=(0, 1))
    mms.fit(data[dense_features])
    data[dense_features] = mms.transform(data[dense_features])
    info("{get_data}MinMaxScaler:min:%s, scale:%s", mms.min_, mms.scale_)

    min_=["%s" for v in mms.min_]
    scale_=["%s" for v in mms.scale_]
    append(pre_param_path, "MinMaxScaler.min_:%s\n" % (",".join(min_)))
    append(pre_param_path, "MinMaxScaler.scale_:%s\n" % (",".join(scale_)))

    # 2.count #unique features for each sparse field,and record dense feature field name
    fixlen_feature_columns = [DenseFeat(feat, 1)                     for feat in dense_features] + \
                             [SparseFeat(feat, data[feat].nunique()) for feat in sparse_features]

    linear_cols = fixlen_feature_columns
    dnn_cols    = fixlen_feature_columns
    fixlen_feature_names = get_fixlen_feature_names(linear_cols + dnn_cols)
    info("{get_dataset}fixlen_feature_columns", fixlen_feature_columns)
    info("{get_dataset}fixlen_feature_names", fixlen_feature_names)
    feature_num=0
    for m, fc in enumerate(fixlen_feature_columns):
        info("{get_dataset} FIELD, index=%s name=%s dim=%s offset=%s" % (m, fc.name, fc.dimension, feature_num+1) )
        append(pre_param_path, "FIELD, index=%s name=%s dim=%s offset=%s\n" % (m, fc.name, fc.dimension, feature_num+1))
        feature_num+=fc.dimension
    print("FEATURE_SIZE=%s\n" % (feature_num))
    append(pre_param_path, "FEATURE_SIZE=%s\n" % (feature_num))

    # 3.generate input data for model
    train, test_rand = train_test_split(data, test_size=float(test_split))

    train_X = [train[name] for name in fixlen_feature_names]
    train_Y = train[[target]].values
    test_rand_X = [test_rand[name] for name in fixlen_feature_names]
    test_rand_Y = test_rand[[target]].values
    info("{get_dataset} dateset size. train_size:%s. test_rand_size:%s. val_split:%s" % (len(train_X[0]),len(test_rand_X[0]),val_split))

    val_split_index=int(len(train_Y)*(1-val_split))
    train_X_ = [col[0:val_split_index] for col in train_X]
    train_Y_ = train_Y[0:val_split_index]
    val_X_ = [col[val_split_index:] for col in train_X]
    val_Y_ = train_Y[val_split_index:]
    cols=linear_cols
    output_dataset_my(train_X_,train_Y_, cols, params["train_path"]+"/data.txt")
    output_dataset_my(val_X_,val_Y_,cols,  params["val_path"]+"/data.txt")
    output_dataset_my(test_rand_X,test_rand_Y, cols, params["test_rand_path"]+"/data.txt")

    output_dataset_fmt(train_X_,train_Y_, params["train_path"]+"_dc/data.txt")
    output_dataset_fmt(val_X_,val_Y_,  params["val_path"]+"_dc/data.txt")
    output_dataset_fmt(test_rand_X,test_rand_Y, params["test_rand_path"]+"_dc/data.txt")

if __name__ == "__main__":

    set_log_path("logs")
    set_log_name("rank_compare")

    params = parse_params({
        "all_path":"../data/seq_data/",
        "src_data":"my.dfm_full_all/data.txt",

        "freq_th":"10",
        "th_spec":"-1",
        "val_split":"0.02",
        "test_split":"0.1",
        "dst_name":"my.dfm",
    })
    params["dst_name"]="8.1.1"
    params["train_path"]="%s/%s_fth%s_%s_full_train"         % (params["all_path"],params["dst_name"], params["freq_th"], params["th_spec"])
    params["val_path"]="%s/%s_fth%s_%s_full_val"             % (params["all_path"],params["dst_name"], params["freq_th"], params["th_spec"])
    params["test_rand_path"]="%s/%s_fth%s_%s_full_test_rand" % (params["all_path"],params["dst_name"], params["freq_th"], params["th_spec"])

    info("train_path:", params["train_path"])
    info("val_path:", params["val_path"])
    info("test_rand_path:", params["test_rand_path"])

    run_dp(params.get("all_path")+"/"+params.get("src_data"),
           float(params.get("val_split")),
           int(params.get("freq_th")),
           params.get("th_spec"),
           float(params.get("test_split")),
           )
