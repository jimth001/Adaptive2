#! /usr/bin/env python
#coding=utf-8
import codecs
import gzip
import hashlib
import json
# ======================================================
# 引用常用的库(其他引用common的模块不用再次引用以下库)
# ======================================================
import math
import os
import re
import pickle
import socket
import sys
import time
import traceback
from multiprocessing import Process
from sklearn import metrics
from networkx.readwrite import json_graph

try:
    import requests
except:
    print("error import requests")
from sklearn import metrics

try:
    from urllib import parse,request
except:
    print("error from urllib import parse,request")
from datetime import datetime, timedelta
from operator import itemgetter
from threading import Thread
try:
    from datasketch import MinHash, MinHashLSH
except:
    print("ERROR import MinHash, MinHashLSH")
#======================================================
#======================================================
import random
import numpy as np
try:
    import matplotlib.pyplot as plt
    from matplotlib import rc
except:
    print("error import matplot")

def check_utf8(desc="CHECK_UTF8"):

    for line in codecs.open("../conf/check_utf8.txt", "rb", "utf-8"):
        line = line.strip()
        check_res=(line=="新浪微博")
        info("*****["+desc+"]check embedding check_res="+ str(check_res), line)

def time_to_sec( t , format="%Y-%m-%d %H:%M:%S"):
    '''
    convert a ISO format time to second
    from:2006-04-12 16:46:40 to:23123123
    把一个时间转化为秒
    '''
    d=datetime.strptime(t,format)
    return time.mktime(d.timetuple())

def sec_to_week( s ):
    t = time.localtime( float(s) )
    return str(t.tm_wday)
def sec_to_hour( s ):
    t = time.localtime( float(s) )
    return str(t.tm_hour)
def sec_to_time( s , format="%Y-%m-%d %H:%M:%S"):
    '''
    convert second to a ISO format time
    from: 23123123 to: 2006-04-12 16:46:40
    把给定的秒转化为定义的格式
    '''
    return time.strftime(format, time.localtime( float(s) ) )

def str_to_time(str_p, str_f='%Y-%m-%d %H:%M:%S'):
    dt = datetime.strptime(str_p,str_f)
    return int(time.mktime(dt.timetuple()))

def rm(path):
    if os.path.exists(path):
        if path.endswith(".txt") or path.endswith(".gz"):
            os.remove(path)

def mkdirs(path):
    if not os.path.exists(path):
        try:
            os.makedirs(path)
        except:
            error("ERROR_creating path:" ,  path)

def mk_path(file_path):
    file_name=file_path.split("/")[-1]
    parent_path=file_path.replace(file_name, "")
    if not os.path.exists(parent_path):
        try:
            os.makedirs(parent_path)
        except:
            error("ERROR_creating path:" ,  parent_path)

def plot_yy(x, y1, y2, x_label="x", y1_label="p", y2_label="r", save_path='0.png', show=False):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(x, y1, '-r', label = y1_label)
    ax.plot(x, y2, '-g', label = y2_label)
    ax.set_xlabel(x_label)
    ax.set_ylim((0, 1))
    ax.grid()
    plt.title(save_path.split("/")[-1])
    plt.savefig(save_path)
    if show==True:
        plt.show()

def plot_ys(x, y_list, x_label="x", y_labels=None, y_min=0, y_max=1, save_path=None, show=True):
    if y_labels:
        y_labels=y_labels.split(",")
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for i,y in enumerate(y_list):
        if y_labels:
            ax.plot(x, y, '-ro', label=y_labels[i])
        else:
            ax.plot(x, y, '-ro' )

    ax.set_xlabel(x_label)
    ax.set_ylim((y_min, y_max))
    ax.grid()
    if save_path:
        plt.title(save_path.split("/")[-1])
        plt.savefig(save_path)
    if show==True:
        plt.show()
    plt.close()

def print_yy(x_list1, p_list1, r_list1):
    for m in range(len(p_list1)):
        print ( "%.1f\t%.3f\t%.3f" % (x_list1[m], p_list1[m], r_list1[m]))
    print("\n")

#=====================================================================
# static
#=====================================================================

def get_min(v_list):
    min = None
    for v in v_list:
        if min is None or v < min:
            min=v
    return min

def get_max(v_list):
    max = None
    for v in v_list:
        if max is None or v > max:
            max=v
    return max

def anlysis_freq(freqs,
                  fid_min=0,
                  freq_min=0,
                  bins_num=50,
                  top_limit=0,
                  top_step=100,
                  save_path_freq="",save_pic_path_freq="",save_pic_path_fea="",
                  show_pic=False):

    freqs_filter = {}
    for fid,freq in freqs.items():
        if fid_min>0 and fid<=fid_min:
            continue
        if freq_min>0 and freq<=freq_min:
            continue
        freqs_filter[fid]=freq

    min_freq=None
    max_freq=None
    for fid,freq in freqs_filter.items():
        if min_freq is None or freq < min_freq:
            min_freq=freq
        if max_freq is None or freq > max_freq:
            max_freq=freq

    # 获得分桶右边界
    bins = np.linspace(start=min_freq, stop=max_freq, num=bins_num+1, endpoint=True)
    hist = [0 for _ in bins]
    for fid,freq in freqs_filter.items():
        h_cur=0
        for h in range(len(bins)-1):
            if freq>=bins[h]:
                h_cur=h+1
        # print("freq %s, bin:%s-%s" %(freq, bins[h_cur-1], bins[h_cur]))
        hist[h_cur]+=1

    #统计特征的频数:
    freq_list=[]
    for fid,freq in freqs_filter.items():
        freq_list.append(freq)
    sorted_list = sort_tuples(freqs_filter.items(), reverse_type=True, index=1)
    top_idxs = []
    top_freqs = []
    if top_limit>0:
        sorted_list=sorted_list[0:top_limit]

    for m in range(0, len(sorted_list), top_step):
        k ,freq = sorted_list[m]
        top_idxs.append(m)
        top_freqs.append(freq)
        if not is_empty(save_path_freq): append(save_path_freq, "{top_freq}\t%s\t%s\t%s\n" % (m, k, freq))
    min = get_min(top_freqs)
    max = get_max(top_freqs)
    statics="{top_freq} SUMMARY. min=%s, max=%s len(top_idxs):%s" % (min, max,len(top_idxs))
    if not is_empty(save_path_freq): append(save_path_freq, statics+"\n")
    info(statics)
    if show_pic or not is_empty(save_pic_path_freq):
        plot_ys(top_idxs, [top_freqs], x_label="top_index",y_min=min, y_max=max, y_labels="freq",
                show=show_pic, save_path=save_pic_path_freq)

    # 统计频数覆盖的特征:
    if show_pic or not is_empty(save_pic_path_fea):
        import pandas as pd
        commutes = pd.Series(freq_list)
        commutes.plot.hist(grid=True, bins=len(bins), rwidth=0.9,color='#607c8e')
        plt.title('freq-feature_nums')
        plt.xlabel('freq')
        plt.ylabel('feature_nums')
        plt.grid(axis='y', alpha=0.75)
        if show_pic:
            plt.show()
        if not is_empty(save_pic_path_fea):
            plt.savefig(save_pic_path_fea)
        plt.close()

    if not is_empty(save_path_freq): append(save_path_freq, "{hist_featurenums} min=%s,max=%s\n" % (get_min(hist), get_max(hist)))
    for m in range(len(bins)):
        if not is_empty(save_path_freq): append(save_path_freq, "{hist_featurenums}[%s]\t%s\t%.3f\n" % (m, bins[m], hist[m]))

def get_fea_freq(train_paths, debug_one=False):
    # get freq
    freq_dict={}
    file_paths=get_sample_files(train_paths)
    example_num=0
    for file_path in file_paths:
        info("{file_path} file_path=%s" % (file_path))
        with smart_file(file_path, "rb") as f:
            for line in f:
                # label\tdict_to_str(features)
                parts = line.split("\t")
                if len(parts)!=2:
                    continue


                example_num+=1
                label, features = parts
                features = parse_svm(features)
                # freq 0 [(1, 0.0), (2, 0.0), (3, 2.833), (4, 1.946), (5, 9.692), (6, 5.659), (7, 0.693), (8, 1.946), (9, 3.951), (10, 0.0), (11, 0.693), (12, 0.0), (13, 1.946), (21, 1.0), (634, 1.0), (1281, 1.0), (45126, 1.0), (70106, 1.0), (70251, 1.0), (70521, 1.0), (77887, 1.0), (78143, 1.0), (78333, 1.0), (89382, 1.0), (93170, 1.0), (134485, 1.0), (137051, 1.0), (137304, 1.0), (142533, 1.0), (176936, 1.0), (177064, 1.0), (179489, 1.0), (180793, 1.0), (181022, 1.0), (219414, 1.0), (219426, 1.0), (219601, 1.0), (231774, 1.0), (231939, 1.0)]
                # print("freq", label, features)
                for k,v in features:
                    freq_dict.setdefault(k, 0)
                    freq_dict[k]+=1
        info("{get_fea_freq} file_path=%s size:%s" % (file_path, len(freq_dict)))

        if debug_one:
            break

    return freq_dict,example_num

def get_fea_mi(train_paths, debug_one=False):
    # get mi:https://blog.csdn.net/BigData_Mining/article/details/81279612
    example_num=0
    freq_x_pos_dict={}
    freq_x_neg_dict={}
    freq_x_dict={}
    freq_pos=0
    freq_neg=0

    file_paths=get_sample_files(train_paths)
    for file_path in file_paths:
        info("{file_path} file_path=%s" % (file_path))
        with smart_file(file_path, "rb") as f:
            for line in f:
                # label\tdict_to_str(features)
                parts = line.split("\t")
                if len(parts)!=2:
                    continue

                example_num+=1
                label, features = parts
                features = parse_svm(features)

                # freq 0 [(1, 0.0), (2, 0.0), (3, 2.833), (4, 1.946), (5, 9.692), (6, 5.659), (7, 0.693), (8, 1.946), (9, 3.951), (10, 0.0), (11, 0.693), (12, 0.0), (13, 1.946), (21, 1.0), (634, 1.0), (1281, 1.0), (45126, 1.0), (70106, 1.0), (70251, 1.0), (70521, 1.0), (77887, 1.0), (78143, 1.0), (78333, 1.0), (89382, 1.0), (93170, 1.0), (134485, 1.0), (137051, 1.0), (137304, 1.0), (142533, 1.0), (176936, 1.0), (177064, 1.0), (179489, 1.0), (180793, 1.0), (181022, 1.0), (219414, 1.0), (219426, 1.0), (219601, 1.0), (231774, 1.0), (231939, 1.0)]
                for k,v in features:
                    freq_x_dict.setdefault(k, 0)
                    freq_x_dict[k]+=1

                    if label=="1":
                        freq_x_pos_dict.setdefault(k, 0)
                        freq_x_pos_dict[k]+=1
                    else:
                        freq_x_neg_dict.setdefault(k, 0)
                        freq_x_neg_dict[k]+=1

                if label=="1":
                    freq_pos+=1
                else:
                    freq_neg+=1

        info("{get_i} file_path=%s size:%s" % (file_path, len(freq_x_dict)))

        if debug_one:
            break

    example_num*=1.0
    p_x_pos_dict={}
    p_x_neg_dict={}
    p_x_dict={}
    p_pos=freq_pos/example_num
    p_neg=freq_neg/example_num
    for k,v in freq_x_pos_dict.items():
        p_x_pos_dict[k]=v/example_num
    for k,v in freq_x_neg_dict.items():
        p_x_neg_dict[k]=v/example_num
    for k,v in freq_x_dict.items():
        p_x_dict[k]=v/example_num

    info("{get_i} p_pos:%.5f, p_neg:%.5f" % (p_pos, p_neg))
    i_x_y_dict={}

    key_list = list(freq_x_dict.keys())
    key_list.sort()
    for m, x in enumerate(key_list):
        i_x_y=0

        p_x = p_x_dict.get(x)

        p_x_pos = p_x_pos_dict.get(x,0)
        if p_x_pos>0:
            i_x_y+=p_x_pos * math.log(p_x_pos/(p_x*p_pos))

        p_x_neg = p_x_neg_dict.get(x,0)
        if p_x_neg>0:
            i_x_y+=p_x_neg * math.log(p_x_neg/(p_x*p_neg))

        i_x_y_dict[x]=i_x_y

        if m<1000:
            info("DEBUG_MI[%s] x:%s, p_x:%s, p_x_pos:%s, p_x_neg:%s, i_x_y:%s freq_x_pos:%s freq_y_pos:%s  freq_x:%s" % (
                 m, x, p_x, p_x_pos, p_x_neg, i_x_y, freq_x_pos_dict.get(x, 0), freq_x_neg_dict.get(x, 0), freq_x_dict.get(x, 0)) )

    return i_x_y_dict, example_num

#=====================================================================

def str_to_set(text):
    res=set()
    for v in text.strip().split(","):
        res.add(v)
    return res

def is_empty(str):
    return str is None or str==""

def get_text(path, coding="utf-8"):
    lines = []
    text = None
    try:
        if (os.path.exists(path)):
            fo = codecs.open(path, "rb", coding)
            text = fo.read()
    finally:
        if fo is not None:
            fo.close()
    return text

def str_to_params(text, default_v):
    params={}
    for k,v in default_v.items():
        params[k]=v
    for part in text.split("&"):
        pair = part.split("=")
        if len(pair)==2:
            params[pair[0]] = pair[1]
            print("***params["+pair[0]+"]", pair[1])
        else:
            print("***bad_params", part)
    return params

# k1=v1&k2=v2
def parse_params(default_v = {}):
    params = default_v
    if len(sys.argv)>1:
        print("shell cmd len:",sys.argv)
        params=str_to_params(sys.argv[1], default_v)

    for k,v in sort_tuples2(params.items(), True, 0):
        print("{def} ******parse_params[%s]=%s" % (k, v))
    if params.get("gpu", "")!="":
        os.environ["CUDA_VISIBLE_DEVICES"] = params["gpu"]
        print('{def} ****** set GPU='+params["gpu"])

    return params

def stamp2time(timestamp = 1462451334, fmt="%Y-%m-%d %H:%M:%S"):
    time_local = time.localtime(timestamp)
    # 转换成新的时间格式(2016-05-05 20:28:54)
    return time.strftime(fmt,time_local)

def parse_raw_features(raw_features_str):
    raw_features={}
    for part in raw_features_str.split("##"):
        pair=part.split("==")
        if len(pair)==2:
            raw_features[pair[0]]=pair[1]
    return raw_features

def get_lines(path):
    lines=[]
    fo=None
    try:
        if(os.path.exists(path)):
            fo = open(path)
            for line in fo:
                line = line.strip()
                if len(line)>0:
                    lines.append(line)
    finally:
        if fo is not None:
            fo.close( )
    return lines

def to_batch_list(items=[], batch_size=10):
    
    batch_list = []
    steps=int(1+len(items)/batch_size)
    for m in range(steps):
        batch=[]
        for n in range(m*batch_size, (m+1)*batch_size):
            if n < len(items):
                batch.append(items[n])
        if len(batch)>0:
            batch_list.append(batch)
    return batch_list

def not_empty_list(seq):
    return seq is not None and len(seq)>0

def len_list(seq):
    if seq is None:
        return 0
    else:
        return len(seq)

def get_seq_mask(n_cur_steps, n_steps, last_only=True):
    # steps * batch_size
    batch_size=len(n_cur_steps)
    mat2 = make_bool((n_steps, batch_size))
    for m in range(batch_size):
        if last_only==True:
            mat2[n_cur_steps[m]-1][m]=True
        else:
            for step_index in range(n_cur_steps[m]):
                mat2[step_index][m]=True
    return mat2
#print("get_seq_mask", get_seq_mask([1,2,3,4], 5, True))
#print("get_seq_mask", get_seq_mask([1,2,3,4], 5, False))

def split(txt, spl):
    if len(txt)==0:
        return []
    return txt.strip().split(spl)

class File(object):

    def __init__(self, path, coding="utf-8"):
        self.lines=[]
        self.offset=0
        self.size=0
        for line in codecs.open(path, "r", coding):
            line = line.strip()
            if len(line) > 0:
                self.lines.append(line)
        self.size=len(self.lines)
    def reset(self):
        self.offset = 0

    def is_end(self):
        return self.offset>=self.size

    def readline(self, reset=False):
        if reset:
            self.offset=0
        if self.is_end():
            return None
        line = self.lines[self.offset]
        self.offset+=1
        return line

def get_matches(content, prefix, surfix):
    beginIndex = content.find(prefix)
    if beginIndex > -1:
        beginIndex += len(prefix)
    endIndex = content.find(surfix, beginIndex)
    matchList = list()

    while endIndex >= beginIndex and beginIndex > -1:
        matchList.append(content[beginIndex: endIndex])

        beginIndex = content.find(prefix, endIndex)
        if beginIndex > -1:
            beginIndex += len(prefix)
        endIndex = content.find(surfix, beginIndex)

    return matchList

def get_match(content, prefix, surfix):
    res = None
    matchlist = get_matches(content, prefix, surfix)
    if len(matchlist) > 0:
        res = matchlist[0]
    return res

def cplot(XYList=[]):
    for (X, Y, cur_label, style) in XYList:
        if len(style)>0:
            plt.plot(X, Y, style, label=cur_label)
        else:
            plt.plot(X, Y, label=cur_label)
            
    plt.legend()
    plt.show()

def batch_split_train_test(dataset_list, test_prob):

    trainset_list=[[] for _ in range(len(dataset_list))]
    testset_list=[[] for _ in range(len(dataset_list))]
    size=len(dataset_list[0])
        
    for k in range(size):
        cur_prob=random.random()
        for m in range(len(dataset_list)):
            if  cur_prob < test_prob:
                testset_list[m].append(dataset_list[m][k])
            else:
                trainset_list[m].append(dataset_list[m][k])
    return trainset_list, testset_list

def split_list(full_seqs, x_len):
    if len_list(full_seqs) <2:
       return [],[]
 
    # split into two parts. limited for X, unlimietd for y.
    split_index = random.randint(1, len(full_seqs) - 1)
    x_full_seqs = full_seqs[max(0, split_index - x_len):split_index]
    y_full_seqs = full_seqs[split_index:]
    return x_full_seqs, y_full_seqs
    
def tf_info(msg):
    print("{*****TF*****}:%s" % (msg))
    
def split_train_val( dataset=[], test_rate=0.1):
    trainvalset, testset = train_test_split( dataset, test_size=test_rate, random_state=8888888)
    return trainvalset, testset

def split_train_val_test(dataset=[], test_rate=0.1, K=8):
    # NOTE: split into [transet], [val_set], test set
    trainset_list = []
    valset_list = []

    trainvalset, testset = train_test_split(dataset, test_size=test_rate, random_state=8888888)
    kf = KFold(n_splits=K, random_state=8888888)
    for trainids, testids in kf.split(trainvalset):
        trainset = []
        valset = []
        for id in trainids:
            trainset.append(trainvalset[id])
        for id in testids:
            valset.append(trainvalset[id])

        trainset_list.append(trainset)
        valset_list.append(valset)

    return trainset_list, valset_list, testset

def load_index(path):
    fr = codecs.open(path, "r", "utf-8")
    indexes={}
    for line in fr:
        pair = line.split("\t")
        if len(pair)!=2:
            continue
        indexes[pair[0]] = pair[1]
    fr.close()
    return indexes

def mkdir(path):
    if not os.path.exists(path):
        os.mkdir(path)
        
LOG_PATH = "../logs"
mkdir(LOG_PATH)
LOG_NAME="common"
def set_log_name(log_name):
    global LOG_NAME
    LOG_NAME = log_name

def set_log_path(log_path):
    global LOG_PATH
    LOG_PATH = log_path
    mkdir(LOG_PATH)

def get_auc(label_list, predict_list):
    if predict_list is None or len(predict_list)==0:
        warn("{get_auc} predict_list is empty")
        return 0.5
    else:
        pos_num=np.asarray(label_list).sum()
        if pos_num>0 and pos_num<len(predict_list):
            auc = metrics.roc_auc_score(label_list, predict_list)
        else:
            warn("{get_auc} predict_list pos_num=%s, len=%s" % (pos_num, len(predict_list)))
            auc = 0.5
        return auc

def get_auc_by_top_percent(origin_seq,top_percent):
    '''
       根据百分比截取topn的样本计算auc，同时返回百分分位点样本数，和对应样本分值
       origin_seq: [(0.35, 0), (0.49, 1), xxx]（升序）
       top_percent: 0.2|0.4|0.6...
    '''
    index = math.ceil(len(origin_seq) * top_percent) - 1
    score = origin_seq[index][0]
    top_seq = origin_seq[0:index+1]

    label_list = list()
    predict_list = list()
    for i, x in enumerate(top_seq):
        predict_list.append(x[0])
        label_list.append(x[1])

    auc = get_auc(label_list, predict_list)

    return index, score, auc

def get_wauc(user_list_map, predict_bar):
    auc_list=[]
    weight_sum=0
    for qid, v_list in user_list_map.items():
        label_list=[]
        predict_list=[]
        pos_num=0
        for y_,label in v_list:
            if y_ < predict_bar:
                continue
            if label==1:
                pos_num+=1

            predict_list.append(y_)
            label_list.append(label)

        if len(predict_list)>0:
            label_list = np.asarray(label_list)
            predict_list = np.asarray(predict_list)
            # print("WAUC_CHECK", qid, label_list, predict_list)
            pos_num=label_list.sum()
            if pos_num>0 and pos_num<len(label_list):
                auc = get_auc(label_list , predict_list)
                weight=len(predict_list) * 0.00001
                weight_sum+=weight
                auc_list.append(auc * weight)

    auc_sum=0
    for auc in auc_list:
        auc_sum+=auc
    wauc = auc_sum/(weight_sum+0.0000000000001)

    return wauc

def get_acc(labels, pred_list, th=0.5):
    hit=0
    for m in range(len(labels)):
        if (pred_list[m]>th and labels[m]==1) or  \
            (pred_list[m]<th and labels[m]==0):
            hit+=1
    return hit/(1e-8+len(labels))


def get_conf_matrix(labels, predicts, th=0.5):
    predicts = np.asarray(predicts)
    test_pred_class = np.where(predicts > th, 1, 0)
    cm=confusion_matrix(labels, test_pred_class)
    return get_conf_matrix_desc(cm)

def get_conf_matrix_temp(labels, predicts, th=0.5):
    predicts = np.asarray(predicts)
    test_pred_class = np.where(predicts > th, 1, 0)
    cm=confusion_matrix(labels, test_pred_class)
    return cm

def get_eval(labels, test_pred_prob, th=0.5):
    # https://blog.csdn.net/ybdesire/article/details/51999995
    test_pred_class = np.where(test_pred_prob > th, 1, 0)
    acc=100.0*metrics.accuracy_score(labels, test_pred_class)
    auc=100.0*metrics.roc_auc_score(labels, test_pred_prob)
    cm=confusion_matrix(labels, test_pred_class)
#    fpr, tpr, thresholds = metrics.roc_curve(y, scores, pos_label=2)
    cmdesc=get_conf_matrix_desc(cm)
    return auc, acc,cmdesc

def get_conf_matrix_desc(conf_matrix):
    # tt    tf  R
    # ft    ff  
    # P         acc
    tt = conf_matrix[1][1]
    tf = conf_matrix[1][0]
    ft = conf_matrix[0][1]
    ff = conf_matrix[0][0]
    R = 100.0*tt/(tt+tf)
    P = 100.0*tt/(tt+ft)
    acc = 100.0*(tt+ff)/(tt+tf+ft+ff)
    posnum=tt+tf
    negnum=ft+ff
    template="ConfMat\tpred_T\tpred_F\tSampleNum\n" \
             +"realT\t%d\t%d\t%d\t%.1f%%\n" \
             +"realF\t%d\t%d\t%d\t\n" \
             +"\t%.1f%%\t\t\t%.1f%%"
            
    return template % (tt, tf, posnum, R, ft, ff, negnum, P, acc)

def eval_rank(res_list, dst_path):
    info("{eval_rank} dst_path="+dst_path)
    fw = codecs.open(dst_path, "wb", "utf-8")
    fw.write("阈值对应的曝光比例\t阈值\tAUC\twauc\t召回率\t精确率\n")
    # 降序.
    res_list = sort_tuples(res_list, reverse_type=True, index=0)
    user_list_map={}
    predict_list=[]
    label_list=[]
    qid_list=[]
    # 传入
    for cols in res_list:

        if len(cols)==2:
            y_,label=cols
            qid=random.randint(0,1000000)
        else:
            y_,label,qid=cols
        predict_list.append(y_)
        label_list.append(label)
        qid_list.append(qid)

        user_list_map.setdefault(qid, [])
        user_list_map[qid].append([y_, label])
        # print(y_, label, qid_list)
    label_list_all = np.array(label_list)

    # AUC计算:
    percent_list=[]
    bar_list=[]
    r_list=[]
    p_list=[]
    auc_list=[]
    wauc_list=[]

    hit_all=label_list_all.sum()
    for top_percent in range(5, 101, 5):
        predict_list_cur = np.array(predict_list[0: int(len(predict_list)*top_percent*0.01)])
        label_list_cur = np.array(label_list[0: int(len(predict_list)*top_percent*0.01)])
        if len(predict_list_cur)==0:
            continue

        auc = get_auc(label_list_cur , predict_list_cur)
        hit_sub = label_list_cur.sum()

        r=hit_sub/hit_all
        p=hit_sub/len(predict_list_cur)

        percent_list.append(top_percent)
        bar_list.append(predict_list_cur[-1])
        r_list.append(r)
        p_list.append(p)
        auc_list.append(auc)
    for bar in bar_list:
        # wauc = get_wauc(user_list_map, bar)
        wauc=0
        wauc_list.append(wauc)

    for m in range(len(percent_list)):
        msg = "%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t" % (percent_list[m], bar_list[m], auc_list[m], wauc_list[m], r_list[m], p_list[m])
        info("{eval_rank}",msg)
        fw.write(msg+"\n" )

    fw.close()

def get_auc2(scores, labels):
    # ref:
    # http://blog.csdn.net/pzy20062141/article/details/48711355
    # http://blog.csdn.net/cherrylvlei/article/details/52958720
    # http://blog.csdn.net/clcron/article/details/8981285
    # 意义：任意给一个正类样本和一个负类样本，正类样本的score有多大的概率大于负类样本的score

    # 按分数降序.
    tuples = []
    for k in range(len(scores)):
        tuples.append((k, scores[k], labels[k]))
    sort_res = sorted(tuples, key=itemgetter(1), reverse=True)

    # 计算AUC: (pos_rank_sum - pos_num*(1+pos_num)/2) / (pos_num*neg_num)
    pos_rank_sum = 0
    pos_num = 0
    neg_num = 0
    for m in range(len(sort_res)):
        (k, score, label) = sort_res[m]
        rank = len(sort_res) - m
        if label > 0:
            pos_rank_sum += rank
            pos_num += 1
        else:
            neg_num += 1
    if pos_num * neg_num==0:
        return 0.5
    
    auc = (pos_rank_sum - pos_num*(1+pos_num)/2.0) *1.0/ (pos_num*neg_num)
    return auc

def naive_auc(preds, labels):  
    """ 
    最简单粗暴的方法 
　　　先排序，然后统计有多少正负样本对满足：正样本预测值>负样本预测值, 再除以总的正负样本对个数 
     复杂度 O(NlogN), N为样本数 
    """  
    n_pos = sum(labels)  
    n_neg = len(labels) - n_pos  
    total_pair = n_pos * n_neg  
  
    labels_preds = zip(labels, preds)  
    labels_preds = sorted(labels_preds, key=lambda x: x[1])  
    accumulated_neg = 0  
    satisfied_pair = 0  
    for i in range(len(labels_preds)):  
        if labels_preds[i][0] == 1:  
            satisfied_pair += accumulated_neg  
        else:  
            accumulated_neg += 1  
  
    return satisfied_pair / float(total_pair)  

def df2list(dataframe):
    data_arr = np.array(dataframe)  # np.ndarray()
    return data_arr.tolist()  # list

def load_table(path, cols, splitter):
    df = pd.read_table(path, sep=splitter, engine='python', header=None, names=cols)
    return df

def gettop(tuples, n, reverse_type=True):
    return sort_tuples(tuples, reverse_type)[0:n]

def sort_tuples(tuples, reverse_type=True, index=1):
    return sorted(tuples, key=itemgetter(index), reverse=reverse_type)

def sort_tuples2(tuples, reverse_type=True, index=1):
    return sorted(tuples, key=itemgetter(index), reverse=reverse_type)

def split_trainval_test(examples=[], test_rate=0.1):
    trainvalset, testset = train_test_split(examples, test_size=test_rate, random_state=8888888)
    return trainvalset, testset

def split_examples(examples=[], test_rate=0.1, K=8):
    # NOTE: split into [transet], [val_set], test set
    trainset_list = []
    valset_list = []

    trainvalset, testset = train_test_split(examples, test_size=test_rate, random_state=8888888)
    kf = KFold(n_splits=K, random_state=8888888)
    for trainids, testids in kf.split(trainvalset):
        trainset = []
        valset = []
        for id in trainids:
            trainset.append(trainvalset[id])
        for id in testids:
            valset.append(trainvalset[id])

        trainset_list.append(trainset)
        valset_list.append(valset)

    return trainset_list, valset_list, testset

def plotXYZ(x_list, y_list, z_list, x_title="X", y_title="Y", z_title="Z"):
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.plot(x_list, y_list, z_list)

    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    ax.set_zlabel(z_title)

    plt.show()

def scatterXYZ(x_list, y_list, z_list, x_title="X", y_title="Y", z_title="Z"):
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.scatter(x_list, y_list, z_list, c='r', marker='o')  # o ^

    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    ax.set_zlabel(z_title)

    plt.show()

def get_random(min, max):
    return random.uniform(min, max)


def appendlist(srclist, dstlist):
    for item in srclist:
        dstlist.append(item)

def write_line(out_path, text, append=True, println=True):
    if append:
        out_mode='a+'
    else:
        out_mode='w+'
    fw = open(out_path, out_mode)
    if println:
        print (text)

    fw.write(text+"\r\n")
    fw.close()

def get_conf(path, var_params={}):
    confMap = {}
    fo = None
    try:
        if (os.path.exists(path)):
            fo = open(path)
            for line in fo.readlines():
                if line.startswith("#"):
                    continue
                pair = line.split("=")
                if len(pair) > 1:
                    curKey = pair[0]
                    curValue = line[len(pair[0]) + 1:len(line)].strip()
                    for k in var_params.keys():
                        v=var_params.get(k)
                        curValue = curValue.replace(k, v)
                    confMap[curKey.strip()] = curValue.strip()
    finally:
        if fo != None:
            fo.close()
    return confMap
    # 通过文件系统持久化的最新ID

def get_list(path):
    res = []
    fo = None
    try:
        if (os.path.exists(path)):
            fo = open(path)
            for line in fo.readlines():
                line = line.strip()
                if line.startswith("#"):
                    continue

                line = line.strip()
                if len(line) > 1:
                    res.append(line)
    finally:
        if fo != None:
            fo.close()
    return res

def get_col(path, col=0, splitter="\\s+"):
    res = []
    fo = None
    try:
        if (os.path.exists(path)):
            fo = open(path)
            for line in fo.readlines():
                line = line.strip()
                if len(line) == 0 or line.startswith("#"):
                    continue

                pair = re.split(splitter, line)
                if len(pair) > col:
                    res.append(pair[col].strip())
    finally:
        if fo != None:
            fo.close()
    return res

class FileV(object):
    def __init__(self, path, defaultV):
        self.defaultV = defaultV
        self.path = path
        self.key = "V"

    def get_int(self):
        return int(self.get())

    def get_float(self):
        return float(self.get())

    def get(self):
        v = get_conf(self.path).get(self.key)
        if v == None:
            v = self.defaultV
        return v

    def set(self, v):
        open(self.path, "w").write("\r\n" + self.key + "=" + str(v))

def copy_with_update(src_path, dst_path, rep_src_arr, rpl_dst_arr):
    lines = get_lines(src_path)
    out_f = open(dst_path, "w")
    for line in lines:
        for m in range(0, len(rep_src_arr)):
            line = line.replace(rep_src_arr[m], rpl_dst_arr[m])
        out_f.write(line)

    out_f.close()

def fix_rec(shape, x, y, w, h, exp_hr_rate):
    # 按照一定的长宽比例扩大区域
    h_img = shape[0]
    w_img = shape[1]
    w_delta = 0.6 * w
    h_delta = (w + w_delta) * exp_hr_rate - h
    x1 = max(0, int(x - w_delta * 0.5))
    y1 = max(0, int(y - h_delta * 0.8))
    x2 = min(w_img - 1, int(x + w + w_delta * 0.5))
    y2 = min(h_img - 1, int(y + h + h_delta * 0.2))

    return x1, y1, x2, y2

def get_md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def get_md5_num(text, size=16):
    return hex2dec(get_md5(text)[0:size])

def sigmoid(v):
    return 1 / (1 + np.exp(-v))

def sigmoid_norm(y):
    y=min(1- 1e-16, y)
    y=max(1e-16, y)
    return y

def rsigmoid(y):
    y=sigmoid_norm(y)
    return - math.log(1/y-1)

# [-1, 1]
def sigmoid_negpos(v, center, big_point):
    return 1 / (1 + np.exp(-(v - center) * (2 / (big_point - center))))

# [0, 1]
def sigmoid_pos(v, center, big_point):
    if (v < center): v = center
    return 2 * (sigmoid_negpos(v, center, big_point) - 0.5)


def strlist_to_str(strlist):
    if len(strlist) > 0:
        return "\"" + "\",\"".join(strlist) + "\""
    else:
        return ""


def json_to_map(text, keys):
    map = {}
    text = text.replace(" ", "") \
        .replace("\t", "") \
        .replace("\r", "") \
        .replace("\n", "") \
        .replace("\v", "") \
        .replace("\b", "") \
        .replace("\f", "")
    for curkey in keys:
        # \"status\":\"true\",
        prefix_list = ["\"" + curkey + "\":\"",
                       "\"" + curkey + "\":[",
                       "\"" + curkey + "\":",
                       "\"" + curkey + "\":",
                       ]
        surfix_list = ["\"",
                       "]",
                       ",",
                       "}",
                       ]
        for m in range(0, len(prefix_list)):
            prefix = prefix_list[m]
            surfix = surfix_list[m]
            # print prefix+"--"+surfix
            match = get_match(text, prefix, surfix)
            if match:
                if surfix == "]":
                    map[curkey] = match.strip(',').split(',')
                else:
                    map[curkey] = match
                break
    return map

def get_date_str():
    return time.strftime('%Y-%m-%d', time.localtime(time.time()))

def get_time_str(format='%Y-%m-%d %H:%M:%S'):
    return time.strftime(format, time.localtime(time.time()))

def get_date_range(dt_begin='20190222', dt_end='20190322', reverse=False):
    dt_list=[]
    dt_cur = dt_begin
    while dt_cur <= dt_end:
        dt_list.append(dt_cur)
        dt_cur=add_days(dt_cur, 1)

    dt_list.sort(reverse=reverse)

    return dt_list

def read_lines(path):
    lines=[]
    with codecs.open(path, "r", "utf-8") as f:
        for line in f:
            line = line.strip()
            if line=="":
                continue
            lines.append(line)

    return lines

def get_time():
    return time.time()

def sleep(sec):
    time.sleep(sec)
def get_ms():
    t = time.time()
    return (int(round(t * 1000)))

def get_pre_sec(offset, fmt="%Y%m%d_%H%M%S"):
    pre_time = time.localtime(time.time()-offset)
    return time.strftime(fmt, pre_time)

def get_sec(dt="20180101-000000"):
    dt = datetime.strptime(dt, "%Y%m%d-%H%M%S")
    return int(time.mktime(dt.timetuple()))

def add_days(date_str, offset, fmt='%Y%m%d'):
    dt = datetime.strptime(date_str, fmt)
    delta = timedelta(days=offset)
    return (dt + delta).strftime('%Y%m%d')

def get_pre_month(now_time, delta):
    m = int(now_time[4:6])
    y=""
    if m>delta:
        m-=delta
        y=now_time[0:4]
    else:
        m = (m+12*(1+int((delta-m)/12)))-delta
        y=str( int(now_time[0:4])-1)
    if m>=10:
        bin = y+str(m)
    else:
        bin = y+"0"+str(m)
    return bin

def append(path, txt):
    f = codecs.open(path, 'a+', "utf-8")
    f.write(txt)
    f.close()

def LOG_INFO(*msg):
    path =  "logs/common.log"
    text = "%s\tINF\t" % (time.strftime('%Y%m%d-%H%M%S', time.localtime(time.time())))
    for v in msg:
        text+=","+str(v)
    print (text)
    f = codecs.open(path, 'a+', "utf-8")
    f.write(text + "\r\n")
    f.close()

def debug(*msg):
    path = LOG_PATH + "/"+LOG_NAME+"_" + get_date_str() + ".log"
    text = get_time_str('%Y%m%d-%H%M%S') + " DEB "
    for v in msg:
        text+=","+str(v)
    print (text)
    append(path, text + "\r\n")

def hl(title):
    info("{def} %s ***************************************************" % title)

def info(*msg):
    path = LOG_PATH + "/"+LOG_NAME+"_" + get_date_str() + ".log"
    text = get_time_str('%Y%m%d-%H%M%S') + " INF "
    for v in msg:
        text+=","+str(v)
    print (text)
    append(path, text + "\r\n")


def warn(*msg):
    path = LOG_PATH + "/"+LOG_NAME+"_" + get_date_str() + ".log"
    text = get_time_str('%Y%m%d-%H%M%S') + " WAR "
    for v in msg:
        text+=","+str(v)
    print (text)
    append(path, text + "\r\n")


def error(*msg):
    path = LOG_PATH + "/"+LOG_NAME+"_" + get_date_str() + ".log"
    text = get_time_str('%Y%m%d-%H%M%S') + " ERR "
    for v in msg:
        text+=","+str(v)
    print (text)
    append(path, text + "\r\n")


def train_info(msg):
    path = LOG_PATH + "/training_" + get_date_str() + ".log"
    text = get_time_str() + "\tINF\t" + msg
    print (text)
    append(path, text + "\r\n")


def test_info(msg):
    path = LOG_PATH + "/testing_" + get_date_str() + ".log"
    text = get_time_str() + "\tINF\t" + msg
    print (text)
    append(path, text + "\r\n")

def get_dirs(root_path):
    res_dirs = []
    for cur_path, dirs, fs in os.walk(root_path):
        for dir in dirs:
            if dir.startswith("."):
                continue
            dir_path=os.path.join(cur_path, dir)
            res_dirs.append(dir_path)
    return res_dirs

def get_files(root_path):
    if root_path is None or root_path=="" or not os.path.exists(root_path):
        return []

    files = []
    for cur_path, dirs, fs in os.walk(root_path):
        for f in fs:
            if f.startswith("."):
                continue
            file_path=os.path.join(cur_path, f)
            files.append(file_path)
    return files

def get_dt_list(dt_range):
    dt_set=set()
    dt_begin = dt_range.split("_")[0][0:8]
    dt_end = dt_range.split("_")[1][0:8]
    dt_cur=dt_begin
    while dt_cur <= dt_end:
        dt_set.add(dt_cur)
        dt_cur = add_days(dt_cur, 1)

    dt_list=list(dt_set)
    return  dt_list
def set_gpu(params):
    if params.get("gpu") != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = params["gpu"]
        info('*******GPU=' + params["gpu"])

#***************************

def wait_for_file(path,sleep_for_file_complete=60, max_try=24*60):
    span=60
    found=False
    for m in range(max_try):
        if os.path.exists(path):
            info("wait_for_file*** got it", path)
            time.sleep(sleep_for_file_complete)
            found=True
            break
        else:
            if random.random()<0.1: info("wait_for_file*** not ready", path)
            time.sleep(span)
    if not found:
        error("{wait_for_file} Failed after maxtry", path, max_try*span)
        sys.exit(0)
def read_file(path):
    if not os.path.exists(path):
        info("missing path", path)
        return ""
    else:
        text=""
        with codecs.open(path, "rb", "utf-8") as f:
            for line in f:
                line = line.strip()
                if line=="" or line.startswith("#")or line.startswith("//"):
                    continue
                text+=line
        return text

def load_json(path):
    conf_text=read_file(path)
    return json.loads(conf_text.strip(),encoding="utf-8")


def http_get(url, params=None, header_dict=None):
    return requests.get(url).text

def http_post(host, port,params):
    # http_post()
    import requests
    import json
    req_url = 'http://%s:%s' % (host, port)
    res=None
    post_data=None
    try:
        if isinstance(params, str):
            post_data=params
        else:
            post_data=json.dumps(params)
        r = requests.post(req_url, data=post_data, headers={'Connection': 'close', 'content-type':'application/json'})
        res = json.loads(r.text)
    except Exception as e:
        error("{IndexClient}do_req Exception ", req_url, post_data, e)
    return res

'''把时间戳转化为时间: 1479264792 to 2016-11-16 10:53:12'''
def TimeStampToTime(timestamp):
    timeStruct = time.localtime(timestamp)
    return time.strftime('%Y-%m-%d %H:%M:%S',timeStruct)

'''获取文件的访问时间'''
def get_FileAccessTime(filePath):
    t = os.path.getatime(filePath)
    return TimeStampToTime(t)

'''获取文件的创建时间'''
def get_FileCreateTime(filePath):
    t = os.path.getctime(filePath)
    return TimeStampToTime(t)

'''获取文件的修改时间'''
def get_FileModifyTime(filePath):
    t = os.path.getmtime(filePath)
    return TimeStampToTime(t)

def remove(path):
    if os.path.exists(path):
        os.remove(path)
        info("{remove} path="+path)

def printDF(df, rowmax=0, colmax=0):
    row_num=0
    for index, row in df.iterrows():   # 获取每行的index、row
        col_num=0
        line=""
        for col_name in df.columns:
            line =  ('%s%s\t' % (line, row[col_name]))
            if (col_num > colmax) and (colmax>0):
                break
            col_num+=1
        print (line)
        if (row_num > rowmax) and (rowmax>0):
            break
        row_num+=1

def set2str(cur_set):
    cur_list = []
    for v in cur_set:
        cur_list.append(v)
    cur_list.sort()
    return "#".join(cur_list)


def batch_process(process_func, tasks, batch_size=5):
    if batch_size==1:
        info("process one-by-one.")
        for task in tasks:
            process_func(task)
    else:
        info("process multi-thread.")
        index=0
        while index < len(tasks):
            # get a batch.
            batch_tasks=[]
            for m in range(batch_size):
                if m+index>=len(tasks):
                    break
                batch_tasks.append(tasks[m+index])

            # process batch.
            t_list=[]
            for task in batch_tasks:
                t = Thread(target = process_func, args =(task,))
                t.start()
                t_list.append(t)
            for t in t_list:
                t.join()
            info("processed batch", index, len(batch_tasks))
            index+=batch_size

def process_batch_p(func, task_list, thread_num):
    if thread_num<=1 or len(task_list)<=1:
        func(task_list)
    else:
        t_list=[]
        batch_size=max(int(len(task_list)/thread_num), 1)
        info("process_batch_p, batch_size", batch_size)
        for k in range(0, len(task_list), batch_size):
            info("[FLOW]process_batch_p start", k)
            t = Process(target = func, args =(task_list[k:k+batch_size],))
            t_list.append(t)
            t.start()
        # for k in range(0, len(task_list), batch_size):
        #     t = Thread(target = self.process_batch_embs, args =(task_list[k:k+batch_size],))
        #     t_list.append(t)
        #     t.start()
        for t in t_list:
            t.join()

def process_batch_t(func, task_list, thread_num, join=True):
    if thread_num<=1 or len(task_list)<=1:
        func(task_list)
        return None
    else:
        t_list=[]
        batch_size=max(int(len(task_list)/thread_num), 1)
        # info("process_batch_t, batch_size", batch_size)
        for k in range(0, len(task_list), batch_size):
            # info("[FLOW]process_batch_t start", k)
            t = Thread(target = func, args =(task_list[k:k+batch_size],))
            t_list.append(t)
            t.start()
        # for k in range(0, len(task_list), batch_size):
        #     t = Thread(target = self.process_batch_embs, args =(task_list[k:k+batch_size],))
        #     t_list.append(t)
        #     t.start()
        if join:
            for t in t_list:
                t.join()
        return t_list

def run(cmd):
    res = []
    for line in os.popen(cmd).readlines():
        res.append(line.strip())
    return res

def map_to_str(cur_map, is_float=True, spliter1="==", spliter2="##"):
    if cur_map:
        info_list = []
        for k,v in cur_map.items():
            if is_float==True:
                v = ("%.3f" % float(v))
            info_list.append(str(k)+spliter1+ v)
        return spliter2.join(info_list)
    else:
        return ""

def list_to_str(v_list, sp='\t'):
    res=""
    for m in range(len(v_list)):
        if m>0:
            res+=sp

        res+=str(v_list[m])
    return res

def dict_to_str(map):
    v_list= ["%d:%s" % (k,n_f(v)) for k,v in sort_tuples(map.items(), reverse_type=False, index=0)]
    return  " ".join(v_list)

def to_fea_dict(v_list):
    v_map=dict()
    for m,v in enumerate(v_list):
        v_map[m]=v
    return v_map

def tuples_to_str2(cur_list, spliter1="==", spliter2="##"):
    if cur_list:
        info_list = []
        for (k,v) in cur_list.items():
            info_list.append(str(k)+spliter1+ str(v))
        return spliter2.join(info_list)
    else:
        return ""
def tuples_to_str(cur_list, is_float=True, spliter1="==", spliter2="##"):
    if cur_list:
        info_list = []
        for (k,v) in cur_list:
            if is_float==True:
                v = ("%.3f" % float(v))
            info_list.append(str(k)+spliter1+ v)
        return spliter2.join(info_list)
    else:
        return ""

def get_item_title(mid, delay_s=0.1):
    res=""
    try:
        url="https://m.weibo.cn/status/"+mid
        page= http_get(url)
        res = get_match(page, "\"text\"", "\"textLength\"")
        # print(res)
        if res:
            mark_list = get_matches(res, "<", ">")

            for mark in mark_list:
                res = res.replace("<"+mark+">", "")

            res = res.replace("\"", "").replace(":", "").replace("\t", " ").replace("\r", " ").replace("\n", " ")
        else:
            res=""

        if delay_s>0:
            time.sleep(delay_s)

        info("http_get", url, res)

    except:
        info("ERR_PROCESSING:" + mid)

    return res.strip()

def get_samples_list(cache_sample_path, v_list,  sample_limit):
    sample_list = []

    if cache_sample_path and os.path.exists(cache_sample_path):
        warn("重用上次样本", cache_sample_path)
        with codecs.open(cache_sample_path, "rb", "utf-8") as eval_f:
            for line in eval_f:
                line = line.strip()
                if line=="" or line.startswith("#"):
                    continue
                v_list = [float(v) for v in line.split(",")]
                sample_list.append(v_list)
    else:
        count = len(v_list)
        if sample_limit ==0 or count < sample_limit:
            sample_list = v_list
        else:
            for m in range(sample_limit):
                index = int((count-1) * random.random())
                sample_list.append(v_list[index])

        if cache_sample_path:
            warn("记录新抽样的样本", cache_sample_path, count, sample_limit)
            with codecs.open(cache_sample_path, "wb", "utf-8") as sample_f:
                for line in sample_list:
                    vstr_list = [str(v) for v in line]

                    sample_f.write(",".join(vstr_list)+"\r\n")

    return sample_list

def get_samples(sample_path, cache_sample_path, sample_limit):

    sample_rate=1.0
    b_sample=False
    if sample_limit >0:
        count=0
        with codecs.open(sample_path, "rb", "utf-8") as eval_f:
            for line in eval_f:
                line = line.strip()
                if line=="" or line.startswith("#"):
                    continue
                count+=1

        if count>sample_limit:
            b_sample=True
            sample_rate = sample_limit*1.0/count

    count=0
    sample_list=[]
    if cache_sample_path and os.path.exists(cache_sample_path):
        warn("重用上次样本", cache_sample_path)
        with codecs.open(cache_sample_path, "rb", "utf-8") as eval_f:
            for line in eval_f:
                line = line.strip()
                if line=="" or line.startswith("#"):
                    continue
                sample_list.append(line)
                count+=1
    else:
        with codecs.open(sample_path, "rb", "utf-8") as eval_f:
            for line in eval_f:
                line = line.strip()
                if line=="" or line.startswith("#"):
                    continue
                rand  = random.random()
                if b_sample and (rand > sample_rate or count >= sample_limit):
                    continue
                sample_list.append(line)
                count+=1

        if  cache_sample_path:
            warn("记录新抽样的样本", cache_sample_path, b_sample, len(sample_list),count,sample_rate)
            with codecs.open(cache_sample_path, "wb", "utf-8") as sample_f:
                for line in sample_list:
                    sample_f.write(line+"\r\n")

    return sample_list

#============================cos
def get_ip(x_arr, y_arr):
    if x_arr is None or y_arr is None:
        return 0

    ip = 0
    for m in range(len(x_arr)):
        ip += x_arr[m] * y_arr[m]
    return ip

def get_cos(x_arr, y_arr):
    if x_arr is None or y_arr is None:
        return 0

    cos = 0
    for m in range(len(x_arr)):
        cos += x_arr[m] * y_arr[m]
    sum_x = 0
    for m in range(len(x_arr)):
        sum_x+= x_arr[m]*x_arr[m]
    sum_y = 0
    for m in range(len(y_arr)):
        sum_y+= y_arr[m]*y_arr[m]
    mod=math.sqrt(sum_x)*math.sqrt(sum_y)
    if mod>0:
        cos /= mod
    return cos
def str_2_float_list(v_list):
    return [float(v) for v in v_list]
def norm_by_l2(emb):
    if emb is None:
        return None

    norm_base = 0
    for v in emb:
        norm_base+= v*v
    norm_base=math.sqrt(norm_base)
    if norm_base>0:
        emb =[v/norm_base for v in emb]
    return emb

def get_dot(emb1, emb2):
    if emb1 is None or emb2 is None:
        return 0
    sum=0
    for m in range(len(emb1)):
        sum+=emb1[m]*emb2[m]
    return sum

def get_cos_l2(emb1, emb2):
    if emb1 is None or emb2 is None:
        return 0
    ed=0
    for m in range(len(emb1)):
        ed+=math.pow(emb1[m]-emb2[m],2)
    ed=math.sqrt(ed)
    cos = 1-0.5*ed*ed

    return cos

def get_max_cos(emb_list, cur_emb):
    if emb_list is None:
        return 0
    simi_max=0
    simi_max_idx=-1
    for k, emb in enumerate(emb_list):
        if emb is None:
            continue
        cos = get_cos_l2(cur_emb, emb)
        if cos>simi_max:
            simi_max = cos
            simi_max_idx=k
    return simi_max,simi_max_idx

def get_mean_emb(emb_list):
    if emb_list is None:
        return None

    mean_emb=None
    num=0
    for cur_emb in emb_list:
        if cur_emb is None:
            continue

        num+=1
        if mean_emb is None:
            mean_emb = [x for x in cur_emb]
        else:
            for m in range(0, len(cur_emb)):
                mean_emb[m] += cur_emb[m]

    if num>0 and mean_emb:
        mean_emb=[float(v)/num for v in mean_emb]

    return mean_emb

def get_mini_hash(tokens=[],num_perm=128):
    if len(tokens)==0:
        return None

    mh = MinHash(num_perm)
    for d in tokens:
        mh.update(d.encode('utf8'))
    return mh

def set_processed(path, msg):
    f_log=codecs.open(path, "ab", "utf-8")
    f_log.write(get_time_str()+"\t"+ msg+"\n")
    f_log.close()

def get_processed_set(path, start_time=""):
    process_set=set()
    if os.path.exists(path):
        with codecs.open(path, "rb", "utf-8") as f:
            for line in f:
                line = line.strip()
                if line=="":
                    continue
                parts = line.split("\t")
                if len(parts)!=2:
                    continue
                [time_str,msg] = parts
                time_str = time_str.replace("-", "")
                if start_time!="" and time_str < start_time:
                    continue

                process_set.add(msg)

    return process_set


def get_emb_mean(emb_list):
    mean_emb=None
    for cur_emb in emb_list:
        if mean_emb is None:
            mean_emb = [x for x in cur_emb]
        else:
            for m in range(0, len(cur_emb)):
                mean_emb[m] += cur_emb[m]
    return mean_emb


def parse_svm(svm_text):
    kv_list=[]
    for kv in svm_text.split(" "):
        kv_pair = kv.split(":")
        if len(kv_pair)!=2:
            continue
        (id, v) = kv_pair
        id=int(id)
        v=float(v)
        kv_list.append((id, v))
    return kv_list

def parse_svm_dict(svm_text):
    svm_dict={}
    for k,v in parse_svm(svm_text):
        svm_dict[k]=v
    return svm_dict

def parse_fids(define):
    fid_set=set()

    # u_born,1,8
    [field_name, index_begin, index_end] = define.split(",")[0:3]
    index_begin= int(index_begin)
    index_end  = int(index_end)
    for fid in range(index_begin, index_end+1):
        fid_set.add(fid)
    return fid_set

def parse_fids_g(define_group):
    fid_set=set()
    for define in define_group:
        for fid in parse_fids(define):
            fid_set.add(fid)

    return fid_set

def output_g(G, path):
    info("{def} output_g. path=%s nodes=%s. edges=%s *****" % (path,len(G.nodes()),len(G.edges())) )
    G_json=json_graph.node_link_data(G)
    fw = codecs.open(path, "wb","utf-8")
    fw.write(json.dumps(G_json))
    fw.close()

def load_g(path):
    G_json = json.load(open(path))
    G = json_graph.node_link_graph(G_json)
    info("{def} load_g. path=%s nodes=%s. edges=%s *****" % (path,len(G.nodes()),len(G.edges())) )
    return G

def arr2str(arr, spe, raw=False):
    if raw:
        arr_ls = ["%s" % v for v in arr]
    else:
        arr_ls = ["%.3f" % v for v in arr]
    return spe.join(arr_ls)

def filter_svm(svm_text, keep_fids, default_v=None):
    features=parse_svm(svm_text)
    features_new={}
    for k,v in features:
        if k in keep_fids:
            features_new[k] = v

    if default_v and len(features_new)==0:
        features_new = default_v

    return dict_to_str(features_new)

def get_sample_files(train_paths):
    file_path_list=[]
    for train_path in train_paths.split(","):
        for file_path in get_files(train_path):
            file_path_list.append(file_path)
    return file_path_list

def shuffle(arrays, random_state):
    shuffle_indices = np.arange(len(arrays))
    random_state.shuffle(shuffle_indices)

    res_list=[]
    for idx in shuffle_indices:
        res_list.append(arrays[idx])
    return res_list

def random_neq(l, r, s, rand):
    t = rand.randint(l, r)
    while t in s:
        t = rand.randint(l, r)
    return t

def batch_seq2fea(batch_labels, batch_uids, batch_seqs):
    idxs=[]
    vals=[]
    for r, seq in enumerate(batch_seqs):
        fid_list=[]
        v_list=[]
        for  fid in seq:
            fid_list.append(fid)
            v_list.append(1)

        idxs.append(fid_list)
        vals.append(v_list)

    batch = {"labels": batch_labels,
             "uids":batch_uids,
             "idxs":idxs,
             "vals":vals }
    return batch

def list2str(v_list):
    return ",".join(["%s" % v for v in v_list])

def mat2str(mat):
    lines=[]
    for line in mat:
        line_str=list2str(line)
        lines.append(line_str)
    return "\t".join(lines)

#============================
def hex2dec(string_num):
    return int(string_num.upper(), 16)

def set_to_str(s, spe=","):
    ls = list(s)
    ls.sort()
    return spe.join(ls)

def get_elapse_sec(time_str):
    pre_sec=get_sec(time_str)
    now_sec=get_time()
    return  now_sec - pre_sec

def get_create_time(mid):
    mid_create_time = 515483463 + (mid>> 22)
    return mid_create_time

def s_to_b(s):
    # str to bytes
    return bytes(s, encoding = "utf8")

def b_to_s(b):
# # bytes to str
    return str(b, encoding = "utf-8")

def n_f(v):
    v = "%.6f" % v
    v =  v.rstrip("0")
    if v.endswith("."):
        v +="0"
    return v

def get_hash_index(index_begin, index_end, index):
    index=index_begin + index%(index_end-index_begin)
    return index

def set_hash_freq(index_begin, index_end, index, freqs):
    if index_end<=index_begin:
        return

    index=get_hash_index(index_begin, index_end, index)
    freqs.setdefault(index, 0)
    freqs[index]+=1

def get_hash_id(v, index_begin, index_end):
    index = get_md5_num(v, 32)
    index = get_hash_index(index_begin, index_end, index)
    return index

def get_first_rank(score_list):
    num_less=0
    target=score_list[0]
    for m in range(1, len(score_list)):
        if score_list[m] < target:
            num_less+=1

    rank = len(score_list) - num_less -1

    # arr=np.asarray(score_list)
    # arr = -arr
    # print("rank", rank, arr.argsort().argsort()[0])
    return rank

def get_target_rank(score_target, score_list):
    num_less=0
    for score in score_list:
        if score < score_target:
            num_less+=1

    rank = len(score_list) - num_less
    return rank

#********************************************************
#********************************************************

def get_fs(folder):
    # NOTE: 按目录hash到fs.
    num = get_md5_num(folder, 8)

    fs_list = []
    with codecs.open("../conf/cluster/file_server.conf") as f:
        for line in f:
            line  = line.strip()
            if line =="" or line.startswith("#"):
                continue

            fs_list.append(line)

    if len(fs_list)==0:
        info("Warning ")
        return None

    index = num%len(fs_list)
    return fs_list[index]

def isInt(num):
    try:
        num = int(str(num))
        return isinstance(num, int)
    except:
        return False

def concat_fid_v(Feature,raw_features,fids,fid_findex):
    for i, (fid, v) in enumerate(Feature.items()):
        if fid in fids:
            if raw_features == '':
                raw_features = fid_findex[fid] + '==' + str(v)
            else:
                raw_features = raw_features + '##' + fid_findex[fid] + '==' + str(v)
    return raw_features

def ls_pad(ls, last_num, default_v):
    ls=ls[-last_num:]
    pad_ls = [default_v for _ in range(0,last_num-len(ls))]
    return pad_ls+ls

class MyDataset():
    def __init__(self):
        self.user_ids=[]
        self.item_ids=[]
        self.timestamps=[]
        self.ds_name=""

def save_obj(obj, path):
    info("{def} save obj to %s ***" % path)
    pickle.dump(obj, open(path, 'wb'))

def load_obj(path):
    info("{def} load obj from %s ***" % path)
    obj  = pickle.load(open(path, 'rb'))
    return obj

def get_batch_ids(max_num, seq_len):
    batch_ls=[]
    offset=0
    while offset<max_num:
        batch=[]
        for v in range(seq_len):
            id=offset+v
            if id >=max_num:
                id=max_num-1
            batch.append(id)
        batch_ls.append(batch)
        offset+=seq_len
    return batch_ls

def fc(X, W, B=None, relu=True, np_mode=True):
    if not np_mode:
        if isinstance(X, np.ndarray):
            X = X.tolist()
        if isinstance(W, np.ndarray):
            W = W.tolist()
        if isinstance(B, np.ndarray):
            B = B.tolist()
        R  = len(X)
        C_x= len(X[0])
        C  = len(W[0])
        X_new=[ [0 for c in range(C)] for r in range(R)]
        for r in range(R):
            for c in range(C):
                sum=float(0)
                for m in range(C_x):
                    sum+=X[r][m]*W[m][c]
                if B is not None:
                    sum+=B[c]
                # print(r,c, sum)
                if relu:
                    sum = max(0, sum)
                X_new[r][c]=sum
    else:
        if not isinstance(X, np.ndarray):
            X = np.asarray(X)
        if not isinstance(W, np.ndarray):
            W = np.asarray(W)
        if not isinstance(X, np.ndarray):
            B = np.asarray(B)
        X_new = np.matmul(X, W)
        X_new = np.add(X_new, B)
        X_new = X_new.tolist()
        if relu:
            for r in range(len(X_new)):
                for c in range(len(X_new[0])):
                    if X_new[r][c]<0:
                        X_new[r][c]=0

    return X_new
