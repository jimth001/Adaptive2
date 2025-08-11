#! /usr/bin/env python
#coding=utf-8
import sys
sys.path.append("..")

from common.common import *

#******************************************************************************
# 目标基于同样的测评方法，对比deepctr和自定义的deepfm模型, 检验模型是否存在bug.
#******************************************************************************
names=["id","label","hour","c_1","c_pos","c_s_id","c_s_domain","c_s_cat","c_a_id","c_a_domain","c_a_cat","c_d_id","c_d_ip","c_d_model","c_d_type","c_d_net","c14","c15","c16","c17","c18","c19","c20","c21"]
sparse_features=["c_1","c_pos","c_s_id","c_s_domain","c_s_cat","c_a_id","c_a_domain","c_a_cat","c_d_id","c_d_ip","c_d_model","c_d_type","c_d_net","c14","c15","c16","c17","c18","c19","c20","c21"]
target = 'label'

#*********************
# 样本预处理:
#*********************
def load_data(path, freq_th, freq_spec):
    lines = []

    fea_freqs={}
    print("get freq.")
    with smart_file(path, "r") as f:
        for line in f:
            line =line.strip()
            parts = line.split(",")
            if parts[0]=="id":
                continue

            if len(parts)>1:
                [id,label,hour,
                 c_1,c_pos,c_s_id,c_s_domain,c_s_cat,c_a_id,c_a_domain,c_a_cat,c_d_id,c_d_ip,c_d_model,
                 c_d_type,c_d_net,c14,c15,c16,c17,c18,c19,c20,c21]=parts

                features=[c_1,c_pos,c_s_id,c_s_domain,c_s_cat,c_a_id,c_a_domain,c_a_cat,c_d_id,c_d_ip,c_d_model,
                          c_d_type,c_d_net,c14,c15,c16,c17,c18,c19,c20,c21]
                for i,v in enumerate(features):
                    fea_freqs.setdefault(i, {})
                    cur_freqs=fea_freqs[i]
                    if v not in cur_freqs:
                        cur_freqs[v]=1
                    else:
                        cur_freqs[v]+=1

    print("filter.")
    lines_rawval=[]
    with open(path, "r") as f:
        for line in f:
            line =line.strip()
            parts = line.split(",")
            if parts[0]=="id":
                continue

            if len(parts)>1:
                [id,label,hour,
                 c_1,c_pos,c_s_id,c_s_domain,c_s_cat,c_a_id,c_a_domain,c_a_cat,c_d_id,c_d_ip,c_d_model,
                 c_d_type,c_d_net,c14,c15,c16,c17,c18,c19,c20,c21]=parts

                features=[c_1,c_pos,c_s_id,c_s_domain,c_s_cat,c_a_id,c_a_domain,c_a_cat,c_d_id,c_d_ip,c_d_model,
                          c_d_type,c_d_net,c14,c15,c16,c17,c18,c19,c20,c21]
                fv_new=[]
                for i,v in enumerate(features):
                    if fea_freqs[i][v] < freq_th:
                        v = freq_spec
                    fv_new.append(v)
                lines_rawval.append([label, fv_new])

    print("get index in field")
    fea_index_map={}
    for i,v in enumerate(sparse_features):
        fea_index_map.setdefault(i, {})
    for [label, features] in lines_rawval:
        fea_values = []
        for i,v in enumerate(features):
            fea_index_map.setdefault(i, {})
            cur_indexs=fea_index_map[i]
            if v not in cur_indexs:
                idx = len(cur_indexs)
                cur_indexs[v]=idx
            else:
                idx=cur_indexs[v]
            fea_values.append(idx)

        lines.append([int(label), fea_values])

    return lines,fea_index_map

def get_output(line, fea_indexs):
    offset=1
    label,fea_idxs = line

    fvs=[]
    for i,idx in enumerate(fea_idxs):
        index=offset+idx
        offset+=len(fea_indexs[i])
        fvs.append("%s:1" % (index))

    return "%s\t%s" % (label, " ".join(fvs))

def get_f(path, mode):
    mk_path(path)
    fw=open(path, "w")
    return fw

def run_dp(path, val_split, freq_th=10, th_spec="-1"):

    data, fea_indexs=load_data(path , freq_th, th_spec)
    info("{get_dataset}*********************trainning with:%s freq_th:%s th_spec:%s" % (path, freq_th,th_spec) )

    feature_num=0
    for m,features  in sorted(fea_indexs.items(), key=itemgetter(0), reverse=False):
        info("{get_dataset} FIELD, index=%s name=%s offset=%s, size=%s" % (m, sparse_features[m], feature_num+1, len(features)) )
        feature_num+=len(features)
    print("FEATURE_SIZE=%s\n" % (feature_num))

    # 3.generate input data for model
    info("{样本切分}, ***********随机切分(9:1)")
    fw_train=get_f(params["train_path"]+"/data.txt", "w")
    fw_val=get_f(params["val_path"]+"/data.txt", "w")
    fw_test=get_f(params["test_rand_path"]+"/data.txt", "w")
    random.seed(9527)
    for line in data:
        line_res_str=get_output(line, fea_indexs)+"\n"
        if random.random() < 0.9:
            if random.random() < val_split:
                fw_val.write(line_res_str)
            else:
                fw_train.write(line_res_str)
        else:
            fw_test.write(line_res_str)

    # 9(rest-0.02): 1
    fw_train.close()
    fw_val.close()
    fw_test.close()

if __name__ == "__main__":

    set_log_path("logs")
    set_log_name("rank_compare")

    params = parse_params({
        # 原始样本(路径与文件名):
        "all_path":"../data/avazu",
        "src_data":"data.txt",

        # 样本加工:
        "freq_th":"5",
        "th_spec":"-9999",
        "test_last_percent":"0.1",
        "val_split":"0.02",

        # 切分样本输出目录:
        "train_path":    "../data/avazu/my.dfm_demo_train",
        "val_path":      "../data/avazu/my.dfm_demo_val",
        "test_rand_path":"../data/avazu/my.dfm_demo_test_rand",
        "test_path":     "../data/avazu/my.dfm_demo_test_last",

        # FM 样本参数:
        "full_data":"True", # 是否加载正式的样本

        # TODO: false
        "debug":"True",
    })
    #  DEBUG:
    if params["debug"]=="True":
        params["src_data"]="train-100000.txt"

    if params["full_data"]=="True":
        for key in ["all_path", "train_path","val_path","test_rand_path","test_path"]:
            params[key]=params[key].replace("demo", "full")
            print("Swith to full_data:", key, params[key])
    if params["freq_th"]!="0":
        for key in ["train_path","val_path","test_rand_path","test_path"]:
            params[key]=params[key].replace("my.dfm_", "my.dfm_fth%s_%s_" % (params["freq_th"], params["th_spec"]))
            print("Swith to freqth:", key, params[key])

    # 数据准备(并导出数据用于后续的训练与测试）
    run_dp(params.get("all_path")+"/"+params.get("src_data"),
           float(params.get("val_split")),
           int(params.get("freq_th")),
           params.get("th_spec"))
