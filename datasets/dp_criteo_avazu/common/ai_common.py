#! /usr/bin/env python
#coding=utf-8

import sys
import queue
import numpy as np
import pandas as pd
import tensorflow as tf
try:
    from scipy.sparse import coo_matrix
    from scipy.sparse import csr_matrix
except:
    print("ERROR importing scipy.sparse.coo_matrix")
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
from threading import Thread

sys.path.append("../wei_common")
sys.path.append("..")
from common.common import *

try:
    import  keras
    from keras.engine.training_utils import *
except:
    print("!!! keras not installed.******************")

try:
    import matplotlib.pyplot as plt
    from matplotlib import pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
except:
    print("!!! matplotlib not installed.")

try:
    from sklearn import metrics
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import train_test_split, KFold
except Exception as e :
    print('ERROR loadding sklearn ', e)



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
        
LOG_PATH = "logs"
mkdir(LOG_PATH)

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
    
def get_auc2(scores, labels):

    tuples = []
    for k in range(len(scores)):
        tuples.append((k, scores[k], labels[k]))
    sort_tuples = sorted(tuples, key=itemgetter(1), reverse=True)
    pos_rank_sum = 0
    pos_num = 0
    neg_num = 0
    for m in range(len(sort_tuples)):
        (k, score, label) = sort_tuples[m]
        rank = len(sort_tuples) - m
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

def sort_tuples(tuples, reverse_type=True):
    return sorted(tuples, key=itemgetter(1), reverse=reverse_type)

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

#======================================================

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

def tf_sph(ph_shape, ph_dtype = tf.float32, ph_name=""):
    return tf.sparse_placeholder(shape = ph_shape, dtype = ph_dtype, name =ph_name)

def tf_sq6_var(shape, uniform_range, tf_name):
    uni=tf.random_uniform( shape, -uniform_range, uniform_range, tf.float32)
    return tf.Variable(uni, name=tf_name)

def to_sparse_mat(r_size, c_size, row, col, data):
    return coo_matrix((data,(row,col)),shape=(r_size,c_size))

def to_tf_sparse_mat(r_size, c_size, row, col, data):
    mat=coo_matrix((data,(row,col)),shape=(r_size,c_size))
    return tf.SparseTensorValue(
        np.transpose([np.array(mat.row, dtype=np.int64), np.array(mat.col, dtype=np.int64)]),
        np.array(mat.data, dtype=np.float),
        np.array(mat.shape, dtype=np.int64))

def coo_to_tf_sparse_mat(mat):
    return tf.SparseTensorValue(
        np.transpose([np.array(mat.row, dtype=np.int64), np.array(mat.col, dtype=np.int64)]),
        np.array(mat.data, dtype=np.float),
        np.array(mat.shape, dtype=np.int64))

def to_sparse_onehot(size, index):
    row = [0]
    col = [index]
    data = [1.0]
    mat   = to_sparse_mat(1,size, row, col, data)
    tf_mat = to_tf_sparse_mat(mat)

    return mat, tf_mat

def tf_get_init(method="xavier"):
    if method=="xavier":
        return initializers.xavier_initializer()

def to_sparse_batch_onehot(batch_size, vector_size, index_arr):
    row = [ ]
    col = [ ]
    data = [ ]
    for m in range(len(index_arr)):
        row.append(m)
        col.append(index_arr[m])
        data.append(1.0)
    mat = coo_matrix((data,(row,col)),shape=(batch_size,vector_size))

    tf_mat = tf.SparseTensorValue(
        np.transpose([np.array(mat.row, dtype=np.int64), np.array(mat.col, dtype=np.int64)]),
        np.array(mat.data, dtype=np.float),
        np.array(mat.shape, dtype=np.int64))

    return mat, tf_mat

def tf_init():
    tf.global_variables_initializer().run()

#tf.random_normal(shape=[2,3], mean=0, stddev=1
def to_onehot(size, index, init=None):
    if init is None:
        onehot = np.zeros([size], dtype=float)
    else:
        onehot = init
        for m in range(size):
            onehot[m] = 0
    onehot[index]=1
    return onehot

def to_batch_onehot(batch_size, vector_size, index_arr, init=None):
    if init is None:
        batch = np.zeros(shape=(batch_size, vector_size), dtype=np.float)
    else:
        batch = init
        for b in range(batch_size):
            for v in range(vector_size):
                batch[b, v] = 0

    for b in range(len(index_arr)):
        batch[b , index_arr[b]] = 1.0
    return batch

def tf_xw_b(x, w, b, type=1):
    if type==1:
        return tf.matmul(x, w) + b
    elif type==2:
        return tf.sparse_tensor_dense_matmul(x, w) + b

def padding_mar3(size_1, arr):
    '''
    以二维数组构造三元数组(arr在mar3[-1], 结果填充0).
    '''
    mar3 = np.zeros((size_1, arr.shape[0], arr.shape[1]))
    mar3[-1] = arr

    return mar3

#print("padding_mar3", padding_mar3(5, np.asarray([[1,2],[3,4]])))

def make_bool(shape):
    return np.array(np.zeros(shape), dtype=np.bool)

#print("make_mat2", make_bool( (4,6) ))

def tf_shape_d(inputs, axis):
    # dynamic size
    return tf.shape(inputs)[axis]

def tf_shape_len(inputs):
    return len(inputs.get_shape().as_list())

def tf_shape_s(inputs, axis):
    # static size
    return inputs.get_shape().as_list()[axis]

def tf_copy_row(row, copy_num):
    shapes=[copy_num]
    for _ in range(len(row.shape)):
        shapes.append(1)
    rows= tf.tile(tf.expand_dims(row, 0), shapes)
    info("{def_tf_copy_row}. shape:%s=>%s" % (row.shape, rows.shape))
    return rows

def tf_copy_col(col, copy_num):
    cols=[]
    axis=len(col.shape)
    for _ in range(copy_num):
        cols.append(col)
    cols = tf.stack(cols, axis=axis)
    info("{def_tf_copy_col}. shape:%s=>%s" % (col.shape, cols.shape))
    return cols

def tf_copy_col2(embs, copy_num):
    if copy_num<=1:
        return embs

    shapes = []
    for _ in range(len(embs.shape)):
        shapes.append(1)
    shapes[-1]=copy_num
    embs_new = tf.tile(embs, shapes)
    info("{def}tf_copy_col2 COPY. shape:%s=>%s" % (embs.shape, embs_new.shape))
    return embs_new

def tf_z(inputs, epsilon=1e-8, z_shift=True, stable_min=0,stable_max=0, stable_continue=True):
    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    if z_shift:
        inputs = inputs - mean

    # https://my.oschina.net/u/1459307/blog/2251378
    sd  = ( (variance + epsilon) ** (.5) )
    if stable_min>0 and stable_max>0:
        info("{def} tf_z stable_min=%s stable_max=%s" % (stable_min, stable_max))
        if stable_continue:
            const = 0*sd + stable_min

            sd_raw = sd
            sd    = tf.where(tf.logical_and(tf.less(sd_raw,stable_max), tf.greater(sd_raw,stable_min)),const,sd_raw)
            # with tf.control_dependencies([sd]):
            sd = tf.where(tf.greater(sd_raw,stable_max),sd_raw-(stable_max-stable_min),sd)
        else:
            const = 0*sd + 1

            sd_raw = sd
            sd = tf.where(tf.logical_and(tf.less(sd_raw,stable_max), tf.greater(sd_raw,stable_min)),const,sd_raw)

    z = inputs / sd
    return z
    # return z,sd

def tf_t(inputs, z_shift=True):
    epsilon=1e-8
    # Z = X-u/(S/sqrt(N))
    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    d=tf_shape_s(inputs, -1)
    if z_shift:
        inputs = inputs - mean
    z = inputs / ( ( (variance + epsilon)/d ) ** (.5)  )
    return z

def tf_clip_abs_min(x, min_abs):
    info("{def} tf_clip_abs_min, x=%s, min_abs=%s" % (x.shape, min_abs.shape))
    x_sign= tf.sign(x)
    x_abs = tf.abs(x)

    x_clip=tf.maximum(x_abs, min_abs)
    x_new = x_sign * x_clip

    return x_new

def tf_mask_abs_min(x, min_abs):
    info("{def} tf_mask_abs_min, x=%s, min_abs=%s" % (x.shape, min_abs.shape))
    x_abs = tf.abs(x)

    x_mask=tf.sign(tf.sign(x_abs-min_abs)+1)

    x_new = x_mask * x

    return x_new


def tf_lower_triang(mat):
    return tf.linalg.LinearOperatorLowerTriangular(mat).to_dense()

def tf_field_idxs(inputs):
    # 获得每个Field的编号
    # [B, F, D] -> [B, F]
    B = tf_shape_d(inputs, 0)
    F = tf_shape_d(inputs, 1)
    field_idxs = tf.tile(tf.expand_dims(tf.range(F), 0), [B, 1])
    return field_idxs

def tf_softmax(logits, node_name="Y_"):
    y_=tf.nn.softmax(logits)
    return tf.identity(y_, node_name)

def tf_ce(y, y_, name="cost"):
    ce = -tf.reduce_sum(y *  tf.log(y_))
    return tf.identity(ce, name)

def tf_correct(Y, Y_, name="correct"):
    correct_pred = tf.equal(tf.argmax(Y_,1), tf.argmax(Y,1))
    correct = tf.reduce_sum(tf.cast(correct_pred, tf.float32))
    return tf.identity(correct, name)

def tf_rnn_ce_masks(y, y_, masks, name="cost"):
    y_logy_ = y *  tf.log(y_)
    # 单个output的差熵: S * B
    sum_S_B = tf.reduce_sum(y_logy_, [2])
    # masks: S * B
    sum_S_B_mask = tf.boolean_mask(sum_S_B, masks)
    ce = -tf.reduce_sum(sum_S_B_mask)

    return  tf.identity(ce, name)

def tf_rnn_correct_masks(y, y_, masks, name="correct"):
    # 正确预测量: S * B
    # TODO: get correct num for topN instead of max.

    correct_pred = tf.equal(tf.argmax(y_,2), tf.argmax(y,2))
    correct_pred_mask = tf.boolean_mask(correct_pred, masks)
    correct_pred_mask_num  = tf.cast(correct_pred_mask, tf.float32)
    correct = tf.reduce_sum(correct_pred_mask_num)

    return tf.identity(correct, name)

def tf_str2float(v, out_type=tf.float32):
    return tf.string_to_number(v, out_type=out_type)
def tf_str2int(v, out_type=tf.int32):
    return tf.string_to_number(v, out_type=out_type)

def tf_dropout(v, dropout_keep):
    v = tf.nn.dropout(v, keep_prob=dropout_keep)
    return v

def tf_l2_reg(lambda_w, weights):
    if lambda_w==0:
        return tf.constant(0.0)
    else:
        return tf.reduce_sum(tf.multiply(lambda_w, tf.pow(weights , 2) ))

def tf_each_loss(labels, predictions, epsilon=1e-7):
    losses = -labels*tf.log(predictions + epsilon) - (1 - labels) * tf.log(1 - predictions + epsilon)
    return losses

def tf_l1(lambda_w, weights):
    if lambda_w <= 0.0:
        return tf.constant(0.0)
    else:
        return tf.contrib.layers.l1_regularizer(lambda_w)(weights)

def tf_l2(lambda_w, weights):
    if lambda_w <= 0.0:
        return tf.constant(0.0)
    else:
        return tf.contrib.layers.l2_regularizer(lambda_w)(weights)

def tf_split_string(lines, spe=" ", reshape=(-1,)):
    return tf.reshape(tf.string_split(lines, spe).values, reshape) #  NOTE: string_split只支持[?,].

# 解析svm格式的特征id与val序列[特征数相同]
def tf_parse_svm_features(features_col, field_num):
    # 把输入的lines(svm格式的特征id与val序列，各行特征数相同而且>=1)转换为一个张量[Sample, Feature]=V
    features = tf_split_string(features_col, " ", (-1,))          # [B*F,]
    fe_pairs = tf_split_string(features, ":", (-1, field_num, 2)) # [B, f, 2]
    idxs = tf_str2float(fe_pairs[:, :, 0])
    vals = tf_str2float(fe_pairs[:, :, 1])

    return idxs, vals

def tf_bkd_temp_loss(logits_t, logits_s, T=1, epsilon=1e-7):
    info("{def} tf_bkd_temp_loss(logits_t=%s, logits_s=%s, T=%s)" % (logits_t.shape, logits_s.shape, T) )
    p_t = tf.sigmoid(logits_t/T)
    p_s = tf.sigmoid(logits_s/T)
    loss = - p_t * tf.log(p_s) \
           - (1-p_t) * tf.log(1-p_s+ epsilon)
    return loss

def tf_norm_name(name):
    if name:
        return name.replace("+", "_a_").replace("#", "_n_").replace("-", "_m_")
    else:
        return None

def to_st(lines, s_idxs, f_ks, f_vs):
    def _to_st(params):
        [lines, s_idxs, f_ks, f_vs]=params
        st = tf.SparseTensor(indices=tf.stack([s_idxs,f_ks], 1),
                             values=f_vs,
                             dense_shape=[lines,tf.reduce_max(f_ks)])
        return st

    tile_tensor_a = tf.py_func(_to_st, [lines, s_idxs, f_ks, f_vs], tf.float32)
    return tile_tensor_a

def tf_parse_svmfeatures_sparse(lines, shape):
    # 把输入的lines(svm格式的特征id与val序列，各行特征数不同而且>=1)转换为一个SparseTensor[Sample, Feature]=V
    # lines: tf.constant(["1:0.5 5:0.6","1:0.5","0:0"])
    # bath:  SparseTensorValue(indices=array([[0, 1],[0, 5],[1, 1], [2, 0]]), values=array([0.5, 0.6, 0.5, 0. ]), dense_shape=array([3, 5]))
    cols = tf.string_split(lines, " ")
    pairs = tf.reshape(tf.string_split(cols.values, ":").values,(-1,2))
    s_idxs = cols.indices[:, 0]
    f_ks = tf_str2int(pairs[:, 0], tf.int64)
    f_vs = tf_str2float(pairs[:, 1], tf.float64)
    batch = tf.SparseTensor(  indices=tf.stack([s_idxs,f_ks], 1),
                              values=f_vs,
                              dense_shape=shape)
    return batch

def parse_svm_for_variable_length(x, svm_text):
    try:
        svm_text = str(svm_text, encoding="utf8")
    except TypeError:
        svm_text = svm_text
    kv_list = []
    cnt = 0
    for kv in svm_text.split(" "):
        kv_pair = kv.split(":")
        if len(kv_pair) != 2:
            continue
        (id, v) = kv_pair
        id = int(id)
        v = float(v)
        kv_list.append((x, cnt, id, v))
        cnt += 1
    return kv_list

def tf_parse_variable_length_svmfeatures_sparse_native(col):
    indices = []
    ids = []
    val = []
    max_length = 0
    for sample in col:
        try:
            sample = str(sample, encoding="utf8")
        except TypeError:
            sample = sample
        max_length = max(max_length, len(sample.split(" ")))

    for m, txt in enumerate(col):
        kv_list = parse_svm_for_variable_length(m, txt)
        for (x, y, id, v) in kv_list:
            indices.append([x, y])
            ids.append(id)
            val.append(v)
    ids = tf.SparseTensorValue(indices=indices, values=ids, dense_shape=[len(col), max_length])
    vals = tf.SparseTensorValue(indices=indices, values=val, dense_shape=[len(col), max_length])
    return ids, vals


#
# def tf_l2(emb):
#     return tf.sqrt(tf.reduce_sum(tf.square(emb), 1, True))

def tf_fc_sparse(dim_in, dim_out, x, dense_x=True, pre_type="relu", weight_dict=None, name=None):
    # xavier norm
    par_range = np.sqrt(6.0 / (dim_in + dim_out))
    # share params
    if weight_dict is not None:
        weight = weight_dict.get("%s.%s" % (name, "weight") )
        bias   = weight_dict.get("%s.%s" % (name, "bias") )
        if weight is None:
            weight = tf.Variable(tf.random_uniform([dim_in, dim_out], -par_range, par_range))
            bias = tf.Variable(tf.random_uniform([dim_out],           -par_range, par_range))

            weight_dict["%s.%s" % (name, "weight")] = weight
            weight_dict["%s.%s" % (name, "bias")]   = bias
    else:
        weight = tf.Variable(tf.random_uniform([dim_in, dim_out], -par_range, par_range))
        bias = tf.Variable(tf.random_uniform([dim_out],           -par_range, par_range))

    if dense_x:
        linear = tf.matmul(x, weight) + bias
    else:
        linear = tf.sparse_tensor_dense_matmul(x, weight) + bias
    if pre_type=="relu":
        out = tf.nn.relu(linear)
    elif pre_type=="tanh":
        out = tf.nn.tanh(linear)
    else:
        out=None


    return out

def gelu(X):
    out = 0.5 * (1.0 + tf.erf(X / tf.sqrt(2.0)))
    return out

def output_emb_table(dst_path, sess, table, id_mid_map=None):
    if table is None:
        return

    info("{def}输出mid向量 shape:%s, dst_path:%s *******" % (table.shape,dst_path))
    mk_path(dst_path)
    fw=codecs.open(dst_path, "w", "utf-8")
    table_ = sess.run(table)
    F = tf_shape_s(table, 0)
    for id in range(F):
        emb=table_[id, :]
        if id_mid_map is not None:
            if id not in id_mid_map:
                # print("output_emb_table, missing id=%s ***" % (id))
                continue
            id = id_mid_map.get(id)
        fw.write("%s\t%s\n" % (id, arr2str(emb, ",", raw=True)))
    fw.close()

def tf_dense(inputs, units=1, weight_dict=None, name="", use_bias=True, activation=None, kernel_initializer=None):
    weight=None
    bias  =None
    name_weight="%s_dense_w" % (name)
    name_bias="%s_dense_b" % (name)
    info("{def} tf_dense, name_weight=%s, units=%s use_bias:%s act_name:%s" % (name_weight, units, use_bias,activation))

    if weight_dict is not None:
        # share params
        info("{def} tf_dense, name=%s, use share params*****" % (name))
        weight = weight_dict.get(name_weight )
        bias   = weight_dict.get(name_bias )

    if weight is None:
        weight = tf.get_variable(name_weight, shape=[tf_shape_s(inputs, -1), units], initializer=kernel_initializer)
        bias = tf.get_variable(name_bias, shape=[units])

    if weight_dict is not None:
        weight_dict[name_weight] = weight
        weight_dict[name_bias]   = bias

    outputs = tf.matmul(inputs, weight)
    if use_bias:
        outputs+=bias

    if activation is not None:
        outputs = activation(outputs)

    return outputs

def tf_add_norm(name, inputs, outputs, use_add, use_norm):
    if not use_add and not use_norm:
        return outputs

    info("{def} tf_add_norm name=%s, use_add=%s, use_norm=%s" % (name, use_add, use_norm))
    if use_add and tf_shape_s(inputs,-1)==tf_shape_s(outputs,-1):
        outputs = inputs+outputs
    if use_norm:
        outputs = layer_norm(outputs, name)
    return outputs


def tf_add_norm2(name, inputs, outputs, use_add, norm_type,train_phase=False):
    if not use_add and (norm_type=="" or norm_type=="#"):
        return outputs

    info("{def} tf_add_norm2 name=%s, use_add=%s, norm_type=%s" % (name, use_add, norm_type))
    if use_add and tf_shape_s(inputs,-1)==tf_shape_s(outputs,-1):
        outputs = inputs+outputs
    if norm_type!="" and norm_type!="#":
        if norm_type   == "ln":
            outputs = tf_norm_z(outputs, name, ext_param=True, z_shift=True)
        elif norm_type == "vo-ln":
            outputs = tf_norm_z(outputs, name, ext_param=False, z_shift=False)
        elif norm_type == "bn":
            outputs = tf_batch_norm_layer(outputs, train_phase=train_phase, scope_bn=name)
        else:
            outputs = outputs
    return outputs

def tf_get_active(fn_type=""):
    if fn_type=="sigmoid":
        out = tf.nn.sigmoid
    elif fn_type=="relu":
        out = tf.nn.relu
    elif fn_type=="tanh":
        out = tf.nn.tanh
    elif fn_type=="gelu":
        out = gelu
    else:
        out = None
    return out

def tf_active(x, fn_type=""):
    if fn_type=="sigmoid":
        out = tf.nn.sigmoid(x)
    elif fn_type=="relu":
        out = tf.nn.relu(x)
    elif fn_type=="tanh":
        out = tf.nn.tanh(x)
    elif fn_type=="selu":
        out = tf.nn.selu(x)
    elif fn_type=="l2":
        out = tf.nn.l2_normalize(x)
    elif fn_type=="gelu":
        out = gelu(x)
    else:
        out=x

    return out

def tf_batch_norm_layer(x, train_phase, scope_bn, batch_norm_decay=0.995, z_shift=True, ss=True):
    info("{def} tf_batch_norm_layer.scope_bn=%s z_shift=%s, ss=%s" % (scope_bn,z_shift, ss))
    from tensorflow.contrib.layers.python.layers import batch_norm as batch_norm
    bn_train = batch_norm(x, decay=batch_norm_decay, center=ss, scale=ss, updates_collections=None,
                          # z_shift=z_shift,
                          is_training=True, reuse=None, trainable=True, scope=scope_bn)
    bn_inference = batch_norm(x, decay=batch_norm_decay, center=ss, scale=ss, updates_collections=None,
                              # z_shift=z_shift,
                              is_training=False, reuse=True, trainable=True, scope=scope_bn)
    z = tf.cond(train_phase, lambda: bn_train, lambda: bn_inference)
    return z

def tf_batch_norm2(x, train_phase, scope_bn, z_shift=True, ss=True, decay=0.995,epsilon=0.001):
    info("{def} tf_batch_normv2.scope_bn=%s z_shift=%s, ss=%s" % (scope_bn,z_shift, ss))
    x_bn = tf.layers.batch_normalization(x, center=ss, scale=ss, z_shift=z_shift, training=train_phase, decay=decay,epsilon=epsilon)
    return x_bn

def tf_batch_norm3(x, train_phase, scope_bn, z_shift=True, ss=True, decay=0.995, epsilon=0.001):
    info("{def} tf_batch_norm3.scope_bn=%s z_shift=%s, ss=%s" % (scope_bn,z_shift, ss))
    # https://blog.csdn.net/remanented/article/details/79980486
    with tf.variable_scope(scope_bn):
        # 计算此次批量的均值和方差
        axises = [a for a in range(len(x.shape) - 1)]
        batch_mean, batch_var = tf.nn.moments(x, axises, name='%s_moments' % scope_bn)

        # 滑动平均做衰减
        ema = tf.train.ExponentialMovingAverage(decay=decay)
        def mean_var_with_update():
            ema_apply_op = ema.apply([batch_mean, batch_var])
            with tf.control_dependencies([ema_apply_op]):
                return tf.identity(batch_mean),tf.identity(batch_var)

        # train_phase: 训练阶段计算runing_mean和runing_var，使用mean_var_with_update（）函数; 测试的时候直接把之前计算的拿去用 ema.average(batch_mean)
        mean, var = tf.cond(train_phase, mean_var_with_update, lambda:(ema.average(batch_mean), ema.average(batch_var)))

        inv = 1/ ((var + epsilon) ** 0.5)
        if z_shift:
            outputs = (x - mean) * inv
        else:
            outputs = x * inv

        if ss:
            # 新建两个变量，平移、缩放因子
            beta = tf.Variable(tf.constant(0.0, shape=[x.shape[-1]]), name='%s_beta' % scope_bn, trainable=True)
            gamma = tf.Variable(tf.constant(1.0, shape=[x.shape[-1]]), name='%s_gamma' % scope_bn,trainable=True)
            outputs = outputs * gamma + beta
        return outputs

def tf_cos(q,a):
    pooled_len_1 = tf.sqrt(tf.reduce_sum(q * q, 1))
    pooled_len_2 = tf.sqrt(tf.reduce_sum(a * a, 1))
    pooled_mul_12 = tf.reduce_sum(q * a, 1)
    score = tf.div(pooled_mul_12, pooled_len_1 * pooled_len_2 +1e-8)
    return score

def tf_trunc_norm(name,shape, mean=0, std=0.01, trainable=True):
    info("{def} tf_trunc_norm, name=%s,shape=%s, mean=%s, std=%s trainable=%s" % (name, shape, mean, std,trainable))
    if std==0.0:
        std=0.01
    return tf.Variable(tf.truncated_normal( shape, mean=mean, stddev=std), name=name, trainable=trainable)

def tf_switch_last2(x_v):
    idx_ls=[i for i in range(len(x_v.shape))]
    tmp=idx_ls[-2]
    idx_ls[-2]=idx_ls[-1]
    idx_ls[-1]=tmp
    x_v_t = tf.transpose(x_v,idx_ls)
    return x_v_t

def tf_bool(x, v_min=0):
    return tf.cast(tf.greater(x, v_min), tf.float32)

#****************************************************
# GATE:def tf_lc_norm(name,shape):
    info("{def} tf_lc_norm, name=%s,shape=%s, " % (name, shape))
    return tf.Variable(tf.initializers.lecun_normal(seed=9527), shape, name=name)
def tf_lc_unif(name,shape):
    info("{def} tf_lc_norm, name=%s,shape=%s, " % (name, shape))
    return tf.Variable(tf.initializers.lecun_uniform(shape), name=name)

def tf_glorot(name,shape):
    info("{def} tf_glorot, name=%s,shape=%s, " % (name, shape))
    return tf.get_variable(name, shape)

def tf_zero(name,shape):
    info("{def} tf_zero, name=%s,shape=%s, " % (name, shape))
    return tf.get_variable(name, shape, initializer=tf.zeros_initializer)

def tf_get_f_lens(f_weights, max_len, lambda_w, use_sig=True):
    # 放大, w本身比较小默认0.01
    # f_weights = f_weights * (5 / 0.01)
    if use_sig:
        f_lens= tf.cast((tf.sigmoid(tf.abs(f_weights*lambda_w))-0.5)*2*max_len, tf.int32)
    else:
        f_lens= tf.cast((tf.abs(f_weights*lambda_w)), tf.int32)

    f_lens = tf.minimum(f_lens, max_len)
    return f_lens

def tf_p(p):
    return tf.clip_by_value(p, 1e-8, 1.0)

def tf_f_loss(labels, y_, learn_g=True):
    info("{def} floss is ON, learn_g=%s*******" % learn_g)
    f_p = tf.placeholder(tf.float32, name="f_p")
    f_n = tf.placeholder(tf.float32, name="f_n")

    if learn_g:
        f_g = tf.Variable(tf.zeros([1]))
    else:
        f_g = tf.placeholder(tf.float32, name="f_g")

    # alpha 控制正负样本的影响.
    # gamma 控制难样本的
    p_pos=y_
    p_neg=1-y_

    # loss  = - ∑ log(pi)
    # floss = - ∑ W * pi^g * log(pi)
    pos_loss = -    labels  * f_p *tf.pow(tf_p(1-p_pos), f_g) * tf.log(tf_p(p_pos))
    neg_loss = -(1- labels) * f_n *tf.pow(tf_p(1-p_neg), f_g) * tf.log(tf_p(p_neg))
    loss = tf.reduce_mean( pos_loss + neg_loss)

    return f_p, f_n, f_g, loss

def tf_no_zero(v):
    return tf.cast(tf.cast(v, tf.bool), tf.float32)


def mask_by_len(f_indexs, f_lens, pad_table, fids):
    f_masks       = tf.less(f_indexs, f_lens)
    f_masks       = tf.cast(f_masks, tf.int32)                                                  # [B , F,  D]

    f_pads        = tf.nn.embedding_lookup(pad_table, fids)
    f_embs_masked = tf.where(tf.equal(f_masks, 0), f_pads, f_embs)                              # [B , F,  D]

def build_dataset_input(filepaths, batch_size=8, trainning=True, parse_batch_pre=None, parse_batch_post=None, read_thread_num=10):
    file_type=None
    for filepath in filepaths:
        if filepath.endswith(".gz"):
            file_type="GZIP"
            break
    if file_type=="GZIP":
        filepaths_ = []
        for filepath in filepaths:
            if filepath.endswith(".gz"):
                filepaths_.append(filepath)
        filepaths= filepaths_
    else:
        filepaths_ = []
        for filepath in filepaths:
            if filepath.endswith("txt"):
                filepaths_.append(filepath)
        filepaths= filepaths_

    dataset = tf.data.TextLineDataset(filepaths, file_type)
    dataset = dataset.batch(batch_size, drop_remainder=True)
    if parse_batch_pre:
        dataset = dataset.map(parse_batch_pre, num_parallel_calls=read_thread_num)

    if trainning:
        dataset =  dataset.prefetch(buffer_size=20)\
                           .shuffle(buffer_size=10)

    iter = tf.data.Iterator.from_structure(dataset.output_types,
                                           dataset.output_shapes)
    batch = iter.get_next()
    if parse_batch_post:
        batch = parse_batch_post(batch)

    return batch, iter.make_initializer(dataset)

def typeof(variate):
    type=None
    if isinstance(variate,int):
        type = "int"
    elif isinstance(variate,str):
        type = "str"
    elif isinstance(variate,float):
        type = "float"
    elif isinstance(variate,list):
        type = "list"
    elif isinstance(variate,tuple):
        type = "tuple"
    elif isinstance(variate,dict):
        type = "dict"
    elif isinstance(variate,set):
         type = "set"
    return type



#======================================================
# DS
#======================================================
class DS():

    def __init__(self, dataset):
        from deepctr.inputs import  SparseFeat, DenseFeat

        self.dataset=dataset
        if dataset=="criteo_debug":
            dense_features = ['I' + str(i) for i in range(1, 14)]
            sparse_features = ['C' + str(i) for i in range(1, 27)]
            sparse_dims = [
                103,
                374,
                769,
                1027,
                39,
                8,
                2088,
                63,
                3,
                1388,
                1641,
                789,
                1449,
                25,
                1357,
                869,
                10,
                860,
                358,
                4,
                813,
                8,
                14,
                955,
                39,
                684
            ]
        elif dataset=="criteo":
            dense_features = ['I' + str(i) for i in range(1, 14)]
            sparse_features = ['C' + str(i) for i in range(1, 27)]
            sparse_dims = [
                1443,
                554,
                175780,
                128508,
                305,
                18,
                11930,
                629,
                3,
                41224,
                5160,
                174834,
                3175,
                27,
                11254,
                165205,
                10,
                4605,
                2016,
                4,
                172321,
                17,
                15,
                56455,
                85,
                43355
            ]

        elif dataset=="avazu":
            dense_features = []
            sparse_features = ['C' + str(i) for i in range(1, 22)]
            sparse_dims = [
                            7
                            ,7
                            ,3564
                            ,4325
                            ,25
                            ,5066
                            ,307
                            ,31
                            ,278182
                            ,1242892
                            ,6592
                            ,5
                            ,4
                            ,2483
                            ,8
                            ,9
                            ,431
                            ,4
                            ,68
                            ,169
                            ,60
            ]

        else:
            sparse_dims = []
            sparse_features = []
            dense_features = []

        # 计算各个filedoffset.
        delta_list=[]
        offset=1
        for m, fe_name in enumerate(dense_features):
            delta_list.append(0)
            print("Delta, dense_features[%s], offset=%s" % (dense_features[m], offset))
            offset+=1
        for m, fe_name in enumerate(sparse_features):
            delta_list.append(offset)
            print("Delta, sparse_features[%s], offset=delta:%s" % (sparse_features[m], offset))
            offset+=sparse_dims[m]

        dense_cols = []
        for fe_name in dense_features:
            fe = DenseFeat(fe_name, 1)
            dense_cols.append(fe)

        sparse_cols = []
        for m,fe_name in enumerate(sparse_features):
            fe = SparseFeat(name=fe_name, dimension=sparse_dims[m],
                            use_hash=False, dtype='int32',
                            embedding_name=fe_name, embedding=True)
            sparse_cols.append(fe)

        self.delta_list=delta_list
        self.dense_cols=dense_cols
        self.sparse_cols=sparse_cols
        self.dense_cols_num=len(dense_cols)

    def get_keras_inputs(self):
        return self.dense_cols,self.sparse_cols

    def svm_2_keras(self, svm_str):
        x_list=[]
        for m, x in enumerate(svm_str.split(" ")):
            fid, fv = x.split(":")
            if m < self.dense_cols_num:
                x_list.append(float(fv))
            else:
                x_list.append(int(fid)-self.delta_list[m])
        # print("***svm_str=", x_list[13],svm_str)

        return x_list

#======================================================
# keras
#======================================================
def keras_eval_model(model, X, Y):
    pred = model.predict(X, batch_size=256)
    loss = round(log_loss(Y, pred), 4)
    auc  = round(roc_auc_score(Y, pred), 4)
    acc  = round(get_acc(Y, pred), 4)

    return pred, loss, auc, acc

def keras_fit_model(model_name,
                      model,
                      train_X, train_Y,
                      epochs=3,
                      batch_size=32,
                      eval_steps=1000,
                      val_percent=0.1,
                      shuffle="elem"):

    split_index=int(len(train_Y)*(1-val_percent))
    train_X_ = [col[0:split_index] for col in train_X]
    train_Y_ = train_Y[0:split_index]

    mini_eval_size=max(1, int((len(train_Y)-split_index) * 0.1))
    val_X_mini = [col[split_index:split_index+mini_eval_size] for col in train_X]
    val_Y_mini = train_Y[split_index:split_index+mini_eval_size]
    val_X_full = [col[split_index:] for col in train_X]
    val_Y_full = train_Y[split_index:]

    info('{keras_fit_model.%s} training begin train_set:%s, min_val_set:%s, full_val_set:%s' % (model_name, len(train_Y_), len(val_Y_mini), len(val_Y_full)) )
    num_samples=len(train_Y_)
    steps=int(num_samples/batch_size)
    for epoch in range(epochs):
        # for iter in range(steps):
        #     # train once
        #     batch_X = [col[iter*batch_size:(iter+1)*batch_size] for col in train_X_]
        #     batch_Y = train_Y_[iter*batch_size:(iter+1)*batch_size]
        # global shuffle.
        index_array = np.arange(steps*batch_size)
        if shuffle == 'batch':
            index_array = batch_shuffle(index_array, batch_size)
        elif shuffle == "elem": # default
            np.random.shuffle(index_array)
        batches = make_batches(num_samples, batch_size)

        for iter, (batch_start, batch_end) in enumerate(batches):
            batch_ids = index_array[batch_start:batch_end]
            batch_X_cur=[]
            for col in train_X_:
                batch_X_cur.append([col[batch_id] for batch_id in batch_ids])
            batch_Y_cur=np.asarray([train_Y_[batch_id] for batch_id in batch_ids])

            #[‘loss‘, ‘acc‘, ‘mean_pred‘]
            cost = model.train_on_batch(batch_X_cur, batch_Y_cur)

            # eval once
            if iter%eval_steps == 1  and iter>eval_steps:
                if iter%(eval_steps*10)==1 or  (iter+1)==steps:
                    val_x=val_X_full
                    val_y=val_Y_full
                    set_name="FULL_SET"
                else:
                    val_x=val_X_mini
                    val_y=val_Y_mini
                    set_name="mini_set"
                pred,val_loss,val_auc,val_acc = keras_eval_model(model, val_x, val_y)
                info('{keras_fit_model.%s} epoch-iter[%2d/%2d, %8d/%8d]: train_loss:%.4f train_acc:%.4f val_loss:%.4f val_auc:%.4f val_acc:%.4f @%s_%s' % (
                                                    model_name, epoch, epochs, iter, steps, cost[0], cost[1], val_loss, val_auc, val_acc, set_name,len(val_y)))

        pred,val_loss,val_auc,val_acc = keras_eval_model(model, val_X_full, val_Y_full)
        info('{keras_fit_model.%s} epoch-iter[%2d/%2d]:  val_auc,loss,acc=%.4f %.4f %.4f casenum=%s' % (
                                            model_name, epoch, epochs,  val_auc, val_loss, val_acc, len(val_Y_full)))


    info('{keras_fit_model.%s} training end' % model_name)


def run_read_thread(tasks, batch_window=100):
    def output_batch(x_list, y_list):
        num_samples=len(y_list)
        steps=int(num_samples/batch_size)
        # info('{DataReader} ********run_read_thread begin train_set:%s steps:%s. file_path:%s' % (num_samples,steps,file_path) )
        # for iter in range(steps):
        #     # train once
        #     batch_X = [col[iter*batch_size:(iter+1)*batch_size] for col in train_X_]
        #     batch_Y = train_Y_[iter*batch_size:(iter+1)*batch_size]
        # global shuffle.
        index_array = np.arange(steps*batch_size)
        if shuffle == 'batch':
            index_array = batch_shuffle(index_array, batch_size)
        elif shuffle == "elem": # default
            np.random.shuffle(index_array)

        if ds.dataset.startswith("criteo"):
            field_num=39
        elif ds.dataset=="avazu":
            field_num=21
        batches = make_batches(num_samples, batch_size)
        for iter, (batch_start, batch_end) in enumerate(batches):
            batch_ids = index_array[batch_start:batch_end]
            if len(batch_ids) < batch_size:
                continue

            batch_Y=[]
            batch_X=[[] for _ in range(field_num)]
            for batch_id in batch_ids:
                batch_Y.append(y_list[batch_id])
                for f in range(field_num):
                    batch_X[f].append(x_list[batch_id][f])
            # info("add_one_batch, iter%s" % iter)
            batch_queue.put( (batch_X, batch_Y) )

    # 1. 打乱文件顺序.
    random.shuffle(tasks)
    for (file_path, ds, reader,batch_size,shuffle, batch_queue) in tasks:
        # 2. 加载单个文件.
        with open(file_path, "r") as f:
            x_list = []
            y_list = []
            for line in f:
                parts = line.strip().split("\t")
                if len(parts)==2:
                    x = ds.svm_2_keras(parts[1])
                    y = int(parts[0])
                    x_list.append(x)
                    y_list.append(y)
                    # print("parse", x, y)
                    # 3. 输出文件batch
                    if len(y_list)==batch_window*batch_size:
                        output_batch(x_list, y_list)
                        x_list=[]
                        y_list=[]

            output_batch(x_list, y_list)
            reader.readed+=1
            info('{DataReader} run_read_thread end@file_path:%s' % (file_path) )

class DataReader():
    def __init__(self, dataset, folder, thread_num, batch_size, shuffle="batch", shuffle_window=100):
        self.file_paths=get_files(folder)
        self.thread_num=thread_num
        self.readed=0
        self.batch_size=batch_size
        self.shuffle=shuffle
        self.ds = DS(dataset)
        if thread_num==1:
            self.batch_queue  = queue.Queue()
        else:
            self.batch_queue  = queue.Queue((thread_num+1)*shuffle_window)

    def run_read_threads(self):
        t = Thread(target = self._run_read_threads, args=())
        t.start()

    def _run_read_threads(self):
        self.readed=0
        info('{DataReader} run_read_threads begin' )
        tasks=[]
        for file_path in self.file_paths:
            tasks.append([file_path, self.ds, self, self.batch_size,self.shuffle, self.batch_queue])
        process_batch_t(run_read_thread, tasks, thread_num=self.thread_num)
        info('{DataReader} run_read_threads end' )

    def next(self):
        while self.readed < len(self.file_paths) or \
              (self.readed == len(self.file_paths) and not self.batch_queue.empty()):
            batch = self.batch_queue.get()
            if batch:
                yield batch

def keras_read_all(dataset, test_folder):
    dr = DataReader(dataset, test_folder, thread_num=1, batch_size=256, shuffle="batch")
    dr.run_read_threads()
    if dataset.startswith("criteo"):
        field_num=39
    elif dataset=="avazu":
        field_num=21
    all_Y=[]
    all_X=[[] for _ in range(field_num)]
    for (X, Y) in dr.next():
        for y in Y:
            all_Y.append(y)
        for f, col in enumerate(X):
            for v in col:
                all_X[f].append(v)
    return all_X, all_Y

def keras_eval_model_f(model, dataset, test_folder):
    test_X, test_Y = keras_read_all(dataset, test_folder)
    return keras_eval_model(model, test_X, test_Y)

def keras_fit_model_f(model_name,
                      model,
                      train_folder,
                      test_folder,
                      dataset,
                      thread_num=10,
                      epochs=3,
                      batch_size=32,
                      shuffle="batch"):
    train_dr = DataReader(dataset,train_folder, thread_num, batch_size, shuffle)
    test_X,test_Y=keras_read_all(dataset, test_folder)
    for epoch in range(epochs):
        iter=0
        train_dr.run_read_threads()
        for (batch_X_cur, batch_Y_cur) in train_dr.next():
            #[‘loss‘, ‘acc‘, ‘mean_pred‘]
            cost = model.train_on_batch(batch_X_cur, batch_Y_cur)
            if iter%100==0:
                info("{keras_fit_model_f.%s} epoch-%s, iter-%s:%s" %  (model_name, epoch, iter, cost) )
            iter+=1

        # eval once
        pred,val_loss,val_auc,val_acc = keras_eval_model(model, test_X, test_Y)
        info('{keras_fit_model_f.%s} test_last[%d/%d] test_Y:%s test_auc,loss=%.4f\t%.4f' % (
                                            model_name, epoch, epochs, len(test_Y), val_auc, val_loss))

#======================================================
# Cov blocks
#======================================================
def tf_cov(inputs,
           k_h, k_w, s_h, s_w,
           k_deep=1, channel=1, cov_type="covk", use_bais=True):
    # kernal: 卷积的范围
    # stride: 卷积移动的步长.
    # padding: 不够时填充数据的方式.
    info("{def_cov} input:%s, sizes:%s,%s,%s,%s, cov_type:%s" % (inputs.shape, k_h, k_w, s_h, s_w, cov_type))

    raw_shape=len(inputs.shape)
    if raw_shape==3:
        info("{def_cov}  extend dim for channel:%s" % inputs.shape)
        inputs = tf.expand_dims(inputs, -1)
        channel=1

    if cov_type=="covk":
        #    这个变量是卷积核，卷积核大小是k_h*k_w，通道数k_channel，卷积核深度k_deep.
        kernel_weights = tf.Variable(tf.random_normal([k_h,k_w,channel,k_deep], dtype=tf.float32))
        bias = tf.Variable(tf.random_normal([k_deep], 0, 0.01))
        outputs = tf.nn.conv2d(input=inputs,
                               filter=kernel_weights,
                               strides = [1, s_h, s_w, 1],   # batch, in_height, in_width, in_channels
                               padding= 'SAME')

        if use_bais:
            outputs = tf.nn.bias_add(outputs, bias)

        info("{def_cov} cov pool, outputs.shape:%s use_bais:%s" % (outputs.shape, use_bais) )
    elif cov_type=="covmax":
        outputs = tf.nn.max_pool( value=inputs,
                                   ksize=[1,k_h,k_w,channel],
                                   strides=[1, s_h, s_w, 1],
                                   padding= 'SAME')
        info("{def_cov} max pool, outputs.shape:%s" % outputs.shape)
    elif cov_type=="covavg":
        outputs = tf.nn.avg_pool( value=inputs,
                                   ksize=[1,k_h,k_w,channel],
                                   strides=[1, s_h, s_w, 1],
                                   padding= 'SAME')
        info("{def_cov} avg pool, outputs.shape:%s" % outputs.shape)

    if raw_shape==3:
        outputs = tf.reshape(outputs, [-1, tf_shape_s(outputs, 1), tf_shape_s(outputs, 2)])
        info("{def_cov} reshape, outputs.reshape:%s" % outputs.shape)

    return outputs

def tf_scale_mat(inputs, scale_h, scale_w):
    # 对输入的三维tensor进行缩放.
    info("{def_scale_mat} input:%s scale_h:%s scale_w:%s" % (inputs.shape, scale_h, scale_w) )
    outputs = tf_copy_col(inputs, scale_w)
    outputs = tf.reshape(outputs,[-1, tf_shape_s(outputs, 1), tf_shape_s(outputs, 2)*scale_w])
    info("{def_scale_mat} col copy.outputs:%s", outputs.shape)
    cur_h = tf_shape_s(outputs, -2)
    cur_w = tf_shape_s(outputs, -1)

    tem_list = [outputs for m in range(scale_h)]
    outputs = tf.concat(tem_list, axis=2)
    outputs = tf.reshape(outputs, [-1, cur_h*scale_h, cur_w])
    info("{def_scale_mat} row copy.outputs.shape:%s", outputs.shape)

    return outputs

def tf_cov_scale_mat(inputs, sizes=None, cov_type="covmax", size_def=""):
    if sizes:
        k_h, k_w, s_h, s_w,dst_h, dst_w=sizes
    else:
        parts = size_def.split("-")
        cov_type=parts[0]
        k_h, k_w, s_h, s_w,dst_h, dst_w=[int(v) for v in parts[1:]]

    info("{def_cov_scale_mat} k_sizes=[%s,%s,%s,%s], dst=[%s,%s]" %(k_h,k_w,s_h,s_w, dst_h, dst_w))
    mat_cov = tf_cov( inputs, k_h, k_w, s_h, s_w, cov_type=cov_type)

    scale_h_dst=int(dst_h/tf_shape_s(mat_cov, -2))
    scale_w_dst=int(dst_w/tf_shape_s(mat_cov, -1))
    mat_scale = tf_scale_mat(mat_cov, scale_h_dst, scale_w_dst)

    return mat_cov, mat_scale

def tf_cov_scale_mat_list(inputs, size_def=""):
    mat_cov=inputs

    w_list=[]
    # multi scale:
    for size_def_sub in size_def.split(";;"):
        for m, size_def_sub_cur in enumerate(size_def_sub.split(";")):
            info("{tf_cov_scale_mat_list} m=%s size_def_sub_cur=%s" % (m, size_def_sub_cur))
            mat_cov, mat_scale = tf_cov_scale_mat(mat_cov, size_def=size_def_sub_cur)
            w_list.append(mat_scale)

    return w_list

def tf_shape_3to2(x):
    if tf_shape_len(x)==3:
        x_flat  =tf.reshape(x, [-1, tf_shape_s(x, -2)*tf_shape_s(x, -1)])
    else:
        x_flat=x
    return x_flat

#======================================================
# DCR
#======================================================
from tensorflow.python.keras.layers import Layer
class MyInteractingLayer(Layer):
    """A Layer used in AutoInt that model the correlations between different feature fields by multi-head self-attention mechanism.

      Input shape
            - A 3D tensor with shape: ``(batch_size,field_size,embedding_size)``.

      Output shape
            - 3D tensor with shape:``(batch_size,field_size,att_embedding_size * head_num)``.


      Arguments
            - **att_embedding_size**: int.The embedding size in multi-head self-attention network.
            - **head_num**: int.The head number in multi-head  self-attention network.
            - **use_res**: bool.Whether or not use standard residual connections before output.
            - **seed**: A Python integer to use as random seed.

      References
            - [Song W, Shi C, Xiao Z, et al. AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks[J]. arXiv preprint arXiv:1810.11921, 2018.](https://arxiv.org/abs/1810.11921)
    """

    def __init__(self, att_embedding_size=8, head_num=2, use_res=True, headsup=True,seed=1024, **kwargs):
        if head_num <= 0:
            raise ValueError('head_num must be a int > 0')
        self.att_embedding_size = att_embedding_size
        self.head_num = head_num
        self.use_res = use_res
        self.seed = seed
        self.headsup=headsup
        super(MyInteractingLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        if len(input_shape) != 3:
            raise ValueError(
                "Unexpected inputs dimensions %d, expect to be 3 dimensions" % (len(input_shape)))
        embedding_size = int(input_shape[-1])
        if self.headsup:
            dst_dim=self.att_embedding_size*self.head_num
        else:
            dst_dim=self.att_embedding_size
        info("{def} AutoInt, dst dim=%s" % dst_dim)
        self.W_Query = self.add_weight(name='query', shape=[embedding_size, dst_dim],
                                       dtype=tf.float32,
                                       initializer=tf.keras.initializers.TruncatedNormal(seed=self.seed))
        self.W_key = self.add_weight(name='key', shape=[embedding_size, dst_dim],
                                     dtype=tf.float32,
                                     initializer=tf.keras.initializers.TruncatedNormal(seed=self.seed + 1))
        self.W_Value = self.add_weight(name='value', shape=[embedding_size, dst_dim ],
                                       dtype=tf.float32,
                                       initializer=tf.keras.initializers.TruncatedNormal(seed=self.seed + 2))
        if self.use_res:
            self.W_Res = self.add_weight(name='res', shape=[embedding_size, dst_dim],
                                         dtype=tf.float32,
                                         initializer=tf.keras.initializers.TruncatedNormal(seed=self.seed))

        # Be sure to call this somewhere!
        super(MyInteractingLayer, self).build(input_shape)

    def call(self, inputs, **kwargs):
        # if K.ndim(inputs) != 3:
        #     raise ValueError(
        #         "Unexpected inputs dimensions %d, expect to be 3 dimensions" % (K.ndim(inputs)))

        querys = tf.tensordot(inputs, self.W_Query,
                              axes=(-1, 0))  # None F D*head_num
        keys = tf.tensordot(inputs, self.W_key, axes=(-1, 0))
        values = tf.tensordot(inputs, self.W_Value, axes=(-1, 0))

        # head_num None F D
        querys = tf.stack(tf.split(querys, self.head_num, axis=2))
        keys = tf.stack(tf.split(keys, self.head_num, axis=2))
        values = tf.stack(tf.split(values, self.head_num, axis=2))

        inner_product = tf.matmul(
            querys, keys, transpose_b=True)  # head_num None F F
        self.normalized_att_scores = tf.nn.softmax(inner_product)

        result = tf.matmul(self.normalized_att_scores,
                           values)  # head_num None F D
        result = tf.concat(tf.split(result, self.head_num, ), axis=-1)
        result = tf.squeeze(result, axis=0)  # None F D*head_num

        if self.use_res:
            result += tf.tensordot(inputs, self.W_Res, axes=(-1, 0))
        result = tf.nn.relu(result)

        info("{def} MyAutoInt, inputs=%s WQ=%s result=%s" % (inputs.shape, self.W_Query.shape, result.shape))
        return result

    def compute_output_shape(self, input_shape):

        return (None, input_shape[1], self.att_embedding_size * self.head_num)

    def get_config(self, ):
        config = {'att_embedding_size': self.att_embedding_size, 'head_num': self.head_num, 'use_res': self.use_res,
                  'seed': self.seed}
        base_config = super(MyInteractingLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


def sum_last(outputs, D):
    D_ = tf_shape_s(outputs, -1)
    outputs = tf.reshape(outputs, [tf_shape_d(outputs, 0), int(D_//D), D])
    outputs = tf.reduce_sum(outputs, axis=2)
    outputs = tf.expand_dims(outputs, axis=1)
    info("{def} after sum. shape=%s" % (outputs.shape))

    return outputs

def get_cin(inputs,
            cin_layer_size="",
            cin_split_half=True, l2_reg_cin=0, seed=1024):
    from deepctr.layers.interaction import CIN
    cin_nodes=tf_get_nodes(cin_layer_size)
    cin_out = CIN(cin_nodes,
                   "relu",
                   cin_split_half,
                   l2_reg_cin,
                   seed)(inputs)

    return cin_out
def get_cross(inputs, cross_num, l2_reg_cross=0):
    from deepctr.layers.interaction import CrossNet
    cross_out = CrossNet(cross_num, l2_reg=l2_reg_cross)(inputs)
    return cross_out

def get_int(inputs,att_layer_num, att_embedding_size,att_head_num,att_res=True, headsup=False):
    # from deepctr.layers.interaction import InteractingLayer
    att_input=inputs
    for _ in range(att_layer_num):
        att_input = MyInteractingLayer(att_embedding_size, att_head_num, att_res, headsup)(att_input)
    return att_input

def get_bilinear(inputs, bilinear_type="interaction"):
    from deepctr.layers.interaction import BilinearInteraction
    F=tf_shape_s(inputs, 1)
    D=tf_shape_s(inputs, 2)
    input_ls=[]
    for F_ in range(F):
        emb = inputs[:,1,:]
        emb = tf.expand_dims(emb, axis=1)
        input_ls.append(emb)

    bl = BilinearInteraction()(input_ls)
    return bl


#======================================================
# glu
#======================================================
def tf_glu(name, x_v, x_g, dim_out, active_type=None):
    hl("tf_glu{%s} begin" % name)

    # x_v: [B, F, D1]
    # x_q: [B, F, D2]
    B=tf_shape_d(x_v, 0)
    F = tf_shape_s(x_v, 1)
    D1 = tf_shape_s(x_v, -1)
    w_o = tf_trunc_norm(name="%s_w_o" % name, shape=[D1, dim_out])
    b_o = tf_trunc_norm(name="%s_b_o" % name, shape=[F])
    w_o=tf_copy_row(w_o, B)
    b_o=tf_copy_row(b_o, B)
    b_o=tf_copy_col(b_o, dim_out)
    o = tf.matmul(x_v, w_o)       # [B, F, dim_out] = [B,F, D1]x[D1,dim_out]
    o = tf.add(o, b_o)
    o = tf_active(o, active_type)

    D2 = tf_shape_s(x_g, -1)
    w_a = tf_trunc_norm(name="%s_w_a" % name, shape=[D2, dim_out])
    b_a = tf_trunc_norm(name="%s_b_a" % name, shape=[F])
    w_a=tf_copy_row(w_a, B)
    b_a=tf_copy_row(b_a, B)
    b_a=tf_copy_col(b_a, dim_out)
    a = tf.matmul(x_g, w_a)    # [B, F, dim_out]
    a = tf.add(a, b_a)
    a = tf.sigmoid(a)

    info("{def} tf_glu{%s} x_v:%s x_a:%s dim_out:%s, out:%s, att:%s. active_type=%s" % (name, x_v.shape, x_g.shape, dim_out, o.shape, a.shape, active_type))
    hl("tf_glu{%s} end" % name)
    return tf.multiply(o, a)

#======================================================
# mmoe
#======================================================
def tf_split_by_heads(v, outshape_ref, num_heads):
    if v is None:
        return None

    if num_heads>1 and \
       outshape_ref is not None and  \
       tf_shape_s(outshape_ref,-1) != tf_shape_s(v,-1) :
        #[B*heads, F, d/heads]
        v_ = tf.concat(tf.split(v, num_heads, axis=2), axis=0)
    else:
        v_ = v

    return v_

def tf_get_g_x(name, gate_params):
    emb_self=gate_params.get("emb_self")
    emb_raw =gate_params.get("emb_raw")
    emb_ext =gate_params.get("emb_ext")
    use_self=gate_params.get("use_self")
    use_raw =gate_params.get("use_raw")
    use_ext =gate_params.get("use_ext")
    type_def=gate_params.get("type_def")
    outshape_ref=gate_params.get("outshape_ref")
    num_heads=gate_params.get("num_heads")

    info("{def} tf_get_g_x{%s} use_self:%s, use_raw:%s, use_ext:%s, type_def:%s num_heads:%s, outshape_ref:%s*******"  %(name, use_self, use_raw, use_ext, type_def, num_heads, outshape_ref))
    if gate_params.get("emb_self_nosplit")!="True":
        emb_self=tf_split_by_heads(emb_self, outshape_ref, num_heads)
    emb_raw=tf_split_by_heads(emb_raw, outshape_ref, num_heads)
    emb_ext=tf_split_by_heads(emb_ext, outshape_ref, num_heads)

    gx_list=[]
    if use_self:
        gx_list.append(emb_self)
    if use_raw:
        gx_list.append(emb_raw)
    if use_ext:
        gx_list.append(emb_ext)

    g_x = tf.concat(gx_list, axis=2)

    return g_x

def tf_emb(inputs,
          vocab_size,
          num_units,
          zero_pad=True,
          scale=True,
          l2_reg=0.0,
          scope="embedding"):
    lookup_table = tf.get_variable('lookup_table',
                                   dtype=tf.float32,
                                   shape=[vocab_size, num_units],
                                   #initializer=tf.contrib.layers.xavier_initializer(),
                                   regularizer=tf.contrib.layers.l2_regularizer(l2_reg))
    # id 0 对应的向量值全0
    if zero_pad:
        lookup_table = tf.concat((tf.zeros(shape=[1, num_units]),
                                  lookup_table[1:, :]), 0)
    outputs = tf.nn.embedding_lookup(lookup_table, inputs)

    if scale:
        outputs = outputs * (num_units ** 0.5)
    return outputs,lookup_table

def tf_ln(inputs):
    '''Applies layer normalization. See https://arxiv.org/abs/1607.06450.
    inputs: A tensor with 2 or more dimensions, where the first dimension has `batch_size`.
    epsilon: A floating number. A very small number for preventing ZeroDivision Error.
    Returns:
      A tensor with the same shape and data dtype as `inputs`.
      对于输入[B, F, D], norm针对最后一个维度vec.
      超参beta, gamma 形状都是[D].
    '''
    inputs_shape = inputs.get_shape()
    params_shape = inputs_shape[-1:]
    info("{def}layer_norm.params_shape:%s" % params_shape)

    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    beta= tf.Variable(tf.zeros(params_shape))
    gamma = tf.Variable(tf.ones(params_shape))
    normalized = (inputs - mean) / ( (variance + 1e-8) ** (.5) )
    outputs = gamma * normalized + beta

    return outputs

def ln_share(inputs, scope, epsilon=1e-8, gamma=None, beta=None, beta2=None, beta_rate=0.5):
    info("{def} ln_share scope=%s shape=%s gamma:%s, beta:%s beta2=%s(%.2f)*****" % (scope,inputs.shape, gamma, beta, beta2, (1-beta_rate)))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        inputs_shape = inputs.get_shape()
        params_shape = inputs_shape[-1:]

        mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
        if gamma is None:
            gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        if beta is None:
            beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())

        normalized = (inputs - mean) / ( (variance + epsilon) ** (.5) )

        if beta2 is not None:
            outputs = gamma * normalized + beta*beta_rate + beta2*(1-beta_rate)
        else:
            outputs = gamma * normalized + beta
    return outputs

def ln_share_r(inputs, scope, degree=10.0):
    degree=float(degree)
    info("{def} ln_share_r(scope=%s, shape=%s, scale degree=%s) ****" %(scope, inputs.shape, degree))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        params_shape = inputs.get_shape()[-1:]
        z = tf_z(inputs)
        z_round = tf.round(z*degree)/degree

        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())

    return gamma * z_round + beta

#************************************************************************

def tf_norm_mm(inputs, scope, ext_param=False):
    info("{def} tf_norm_mm.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, ext_param))

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        v_min=tf.reduce_min(inputs, axis=tf_shape_len(inputs)-1, keepdims=True)
        v_max=tf.reduce_max(inputs, axis=tf_shape_len(inputs)-1, keepdims=True)
        outputs =  (inputs-v_min)/(v_max-v_min + tf.constant(1e-8))

        if ext_param:
            params_shape = inputs.get_shape()[-1:]
            gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
            beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
            outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_l2(inputs, scope, ext_param=False):
    info("{def} tf_norm_l2.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, ext_param))

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        outputs =tf.nn.l2_normalize(inputs, axis=tf_shape_len(inputs)-1)

        if ext_param:
            params_shape = inputs.get_shape()[-1:]
            gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
            beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
            outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_t(inputs, scope, ext_param=False, z_shift=True):
    info("{def} tf_norm_t.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, ext_param))
    outputs=tf_t(inputs, z_shift=z_shift)

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return outputs


def tf_norm_rz(inputs, scope, ext_param=False):
    info("{def} tf_norm_rz.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, ext_param))
    outputs=tf.nn.relu(inputs)
    outputs=tf_z(outputs)

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return outputs

def tf_norm_zr(inputs, scope, ext_param=False):
    info("{def} tf_norm_zr.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, ext_param))
    outputs=tf_z(inputs)
    outputs=tf.nn.relu(inputs)

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return outputs

def tf_norm_rlz(inputs, scope, ext_param=False):
    info("{def} tf_norm_rlz.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, ext_param))
    outputs=tf.log(tf.nn.relu(inputs)+1e-8)
    outputs=tf_z(outputs)

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return outputs

def tf_group(inputs, scope, group_def=""):
    info("{def} tf_group.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, group_def))

    # groupG2_Amul_Et
    G=int(get_match(group_def, "G", "_"))
    agg=get_match(group_def, "A", "_")
    extend=get_match(group_def, "E", "_")=="t"

    B=tf_shape_d(inputs, 0)
    D=tf_shape_s(inputs, -1)
    inputs=tf.reshape(inputs, [B, G, D//G])
    if agg=="add":
        outputs = tf.reduce_sum(inputs, axis=1)
    elif agg=="mul":
        input_ls=[]
        for g in range(G):
            input_ls.append(inputs[:,g,:])
        outputs = None
        for g in range(G):
            if outputs is None:
                outputs=input_ls[g]
            else:
                outputs=outputs*input_ls[g]
    if extend:
        outputs=tf.tile(outputs, [1, G])

    return outputs


#  concat版本
#  线性版本
#  权重  版本(softmax)
def tf_norm_st(inputs, scope, mode=""): # mode=raw_concat,dense_concat,dense_mul,wx_mul,softmax_mul
    info("{def} tf_norm_st.inputs=%s, scope=%s, mode=%s" % (inputs.shape, scope, mode))
    epsilon=1e-8
    in_len=tf_shape_len(inputs)

    # 收集所有可能相关的变量.
    # 均值
    mean, var = tf.nn.moments(inputs, [-1], keep_dims=True) # [B, 1]
    sd  = (var + epsilon) ** (.5)                           # [B, 1]
    diff = tf.reduce_mean(inputs - mean, axis=in_len-1, keepdims=True)     # [B, 1]

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        statics = tf.concat([mean, diff, sd**0.5, sd, sd**2, (1/sd)**0.5, 1/sd, (1/sd) **2], axis=tf_shape_len(inputs)-1) # [B, K]
        K = tf_shape_s(statics, -1)

        statics_type,agg_type=mode.split("_")
        if statics_type=="densek":
            for m in range(2):
                statics = tf.layers.dense(statics, units=K)
        elif statics_type=="dense1":
            for m in range(2):
                statics = tf.layers.dense(statics, units=K) #[B, K]
            statics = tf.layers.dense(statics, units=1)     #[B, 1]
        elif statics_type=="wx":
            w1         = tf.get_variable("%s_w1" % scope, [K])
            w2         = tf.get_variable("%s_w2" % scope, [K])
            b1         = tf.get_variable("%s_b1" % scope, [K])
            b2         = tf.get_variable("%s_b2" % scope, [K])
            statics = w1 * statics + b1
            statics = tf.reduce_sum(statics, axis=in_len-1, keepdims=True)
        elif statics_type=="softmax":
            atte         = tf.get_variable("%s_atte" % scope, [K])
            atte         = tf.nn.softmax(atte)
            statics      = statics*atte           # [B, 1]
            statics = tf.reduce_sum(statics, axis=in_len-1, keepdims=True)
        elif statics_type=="raw":
            pass

        if agg_type=="concat":
            outputs = tf.concat([inputs,statics], axis=in_len-1) # [B, D+K]
        elif agg_type=="mul":
            outputs = inputs * statics                           # [B, D]

    return  outputs


def tf_norm_zd(inputs, scope, ext_param=False, z_shift=True):
    info("{def} tf_norm_zd.inputs=%s, scope=%s, ext_param=%s z_shift=%s" % (inputs.shape, scope, ext_param, z_shift))
    epsilon=1e-8

    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    if z_shift:
        inputs = inputs - mean

    sd  = (variance + epsilon) ** (.5)
    sum = tf.reduce_sum(inputs - mean)
    D   = tf_shape_s(inputs,-1)

    outputs = (D-1) * sum  * (1/(sd ** 3)) * inputs

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_z(inputs, scope, ext_param=False, z_shift=True, g_vec=False, b_vec=False, stable_min=0, stable_max=0,stable_continue=True):
    info("{def} tf_norm_z.inputs=%s, scope=%s, ext_param=%s z_shift=%s g_vec=%s b_vec=%s stable[%s ,%s, c%s]" % (
                                            inputs.shape, scope, ext_param, z_shift, g_vec, b_vec,stable_min,stable_max,stable_continue))
    outputs =  tf_z(inputs, z_shift=z_shift,
                    stable_min=stable_min,stable_max=stable_max, stable_continue=stable_continue)

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        if g_vec:
            gamma = tf.get_variable("%s_gamma_vec" % scope, [1], initializer=tf.ones_initializer())
        else:
            gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        if b_vec:
            beta= tf.get_variable("%s_beta_vec" % scope, [1], initializer=tf.zeros_initializer())
        else:
            beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_sz(inputs, scope, ext_param=False, linear=True, z_shift=True):
    info("{def} tf_norm_z.inputs=%s, scope=%s, ext_param=%s linear=%s z_shift=%s" % (
                                    inputs.shape, scope, ext_param, linear, z_shift))

    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    sd  = ( (variance + 1e-8) ** (.5) )
    if z_shift:
        inputs = inputs - mean
    if linear:
        w = tf.get_variable("%s_w" % scope, [1], initializer=tf.ones_initializer())
        b = tf.get_variable("%s_b" % scope, [1], initializer=tf.zeros_initializer())
        scale = tf.sigmoid(w*sd+b)
    else:
        scale = tf.sigmoid(sd)

    outputs = inputs / sd
    outputs = outputs * scale

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return  outputs


def tf_norm_b(inputs, scope, ext_param=True, z_shift=True):
    info("{def} tf_norm_b.inputs=%s, scope=%s, ext_param=%s z_shift=%s " % (inputs.shape, scope, ext_param, z_shift))

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        axes=list(range(len(inputs.get_shape()) - 1))
        mean, variance = tf.nn.moments(inputs, axes=axes)
        if z_shift:
            inputs = inputs-mean
        outputs = inputs / ( (variance + 1e-8) ** (.5) )

        if ext_param:
            params_shape = inputs.get_shape()[-1:]
            gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
            beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
            outputs =  outputs * gamma + beta
        return outputs
#     z = tf.cond(train_phase, lambda: bn_train, lambda: bn_inference)

def tf_norm_bl(inputs, scope, ext_param=True, z_shift_b=False, z_shift_l=False, std_mode="mul"):
    info("{def} tf_norm_bl.inputs=%s, scope=%s, (ext_param=%s z_shift_b=%s z_shift_l=%s tf_norm_bl=%s)" % (inputs.shape, scope, ext_param, z_shift_b, z_shift_l, tf_norm_bl))

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        axes = list(range(len(inputs.get_shape()) - 1))
        mean_b, variance_b = tf.nn.moments(inputs, axes=axes)
        mean_l, variance_l = tf.nn.moments(inputs, [-1], keep_dims=True)
        std_b = (variance_b + 1e-8) ** (.5)
        std_l = (variance_l + 1e-8) ** (.5)

        if z_shift_b:
            inputs = inputs-mean_b
        if z_shift_l:
            inputs = inputs-mean_l
        if std_mode=="add":
            outputs = inputs / (std_b + std_l)
        elif std_mode=="mul":
            outputs = inputs / (std_b * std_l)

        if ext_param:
            params_shape = inputs.get_shape()[-1:]
            gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
            beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
            outputs =  outputs * gamma + beta
        return outputs

def tf_norm_wz(inputs, scope, weight, ext_param=False):
    info("{def} tf_norm_z.inputs=%s, scope=%s, weight=%s ext_param=%s" % (inputs.shape, scope, weight, ext_param))
    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    outputs = (inputs - mean) / ( (weight*variance + 1e-8) ** (.5) )

    if ext_param:
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return  outputs

def tf_z_m(inputs, scope, ss=False, mean_type="sigmoid"):
    info("{def} tf_z_m.inputs=%s, scope=%s, ss=%s mean_type=%s" % (inputs.shape, scope, ss, mean_type))
    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    params_shape = inputs.get_shape()[-1:]

    if mean_type=="sigmoid":
        outputs = (inputs - mean) / ( (variance + 1e-8) ** (.5) ) + tf.sigmoid(mean)
    elif mean_type=="mean_shift" or mean_type=="sd":
        outputs = inputs/( (variance + 1e-8) ** (.5) )
    elif mean_type=="var":
        outputs = inputs/( variance + 1e-8)
    elif mean_type=="mean_raw":
        outputs = (inputs - mean) / ( (variance + 1e-8) ** (.5) ) + mean

    # https://www.cnblogs.com/pinking/p/9349695.html
    elif mean_type=="rbfs":
        outputs = (inputs - mean) ** (2)
        outputs = - outputs / ( 2*(variance + 1e-8) ** (2) )
        outputs =  tf.pow(math.e, - outputs / ( 2*(variance + 1e-8) ** (2) ) )

    elif mean_type=="rbfl":
        center = tf.get_variable("%s_center" % scope, params_shape, initializer=tf.ones_initializer())
        outputs = (inputs - center) ** (2)
        outputs = tf.pow(math.e, - outputs / ( 2*(variance + 1e-8) ** (2) ) )

    elif mean_type=="rbfl3":
        outputs_ls=[]
        for k in range(3):
            center = tf.get_variable("%s_center%s" % (scope, k), params_shape, initializer=tf.ones_initializer())
            outputs_cur = (inputs - center) ** (2)
            outputs_cur =  tf.pow(math.e, - outputs_cur / ( 2*(variance + 1e-8) ** (2)) )

            outputs_ls.append(outputs_cur)
        outputs=tf.reduce_sum(outputs_ls, axis=tf_shape_len(inputs)-1)

    if ss:
        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta  = tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_z_pre(inputs, scope, ext_param=""):
    info("{def} tf_norm_z_pre(ext_param=%s) .inputs=%s, scope=%s" % (ext_param,inputs.shape, scope))
    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)

    g_r=ext_param[0]=="r"
    g_m=ext_param[1]=="m"
    g_v=ext_param[2]=="v"
    b_r=ext_param[3]=="r"
    b_m=ext_param[4]=="m"
    b_v=ext_param[5]=="v"
    add_op=ext_param[6]=="A"
    is_vec=ext_param[7]=="V"
    SS=ext_param[8]=="S"
    act=ext_param[9:]

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        if is_vec:
            nodes=1
        else:
            nodes=tf_shape_s(inputs, -1)

        if add_op:
            init=tf.zeros_initializer()
        else:
            init=tf.ones_initializer()
        if g_r:
            delta = tf.get_variable("%s_gamma" % scope, [nodes], initializer=init)
            if add_op:
                mean = mean + delta
            else:
                mean = mean * delta
        if g_m:
            delta = tf.layers.dense(mean, units=nodes, activation=tf_get_active(act))
            if add_op:
                mean = mean + delta
            else:
                mean = mean * delta
        if g_v:
            delta = tf.layers.dense(variance, units=nodes, activation=tf_get_active(act))
            if add_op:
                mean = mean + delta
            else:
                mean = mean * delta

        if b_r:
            delta= tf.get_variable("%s_beta" % scope, [nodes], initializer=init)
            delta = tf.nn.relu(delta)
            if add_op:
                variance = variance + delta
            else:
                variance = variance * delta
        if b_m:
            delta= tf.layers.dense(mean, units=nodes, activation=tf_get_active(act))
            delta = tf.nn.relu(delta)
            if add_op:
                variance = variance + delta
            else:
                variance = variance * delta
        if b_v:
            delta =  tf.layers.dense(variance, units=nodes, activation=tf_get_active(act))
            delta = tf.nn.relu(delta)
            if add_op:
                variance = variance + delta
            else:
                variance = variance * delta
        outputs = (inputs - mean) / ( (variance + 1e-8) ** (.5) )

        if SS:
            params_shape = inputs.get_shape()[-1:]
            gamma = tf.get_variable("%s_s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
            beta= tf.get_variable("%s_s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
            outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_z_pos(inputs, scope, ext_param=""):
    info("{def} tf_norm_z_pos(ext_param=%s) .inputs=%s, scope=%s" % (ext_param,inputs.shape, scope))
    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    outputs = (inputs - mean) / ( (variance + 1e-8) ** (.5) )

    g_r=ext_param[0]=="r"
    g_m=ext_param[1]=="m"
    g_v=ext_param[2]=="v"
    b_r=ext_param[3]=="r"
    b_m=ext_param[4]=="m"
    b_v=ext_param[5]=="v"
    is_vec=ext_param[6]=="V"
    act=ext_param[7:]

    params_shape = inputs.get_shape()[-1:]
    gamma = tf.ones(shape=params_shape)
    beta  = tf.zeros(shape=params_shape)
    # r##r##relu
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        if is_vec:
            nodes=1
        else:
            nodes=tf_shape_s(inputs, -1)

        if g_r:
            delta = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
            gamma = gamma + delta
        if g_m:
            delta = tf.layers.dense(mean, units=nodes, activation=tf_get_active(act))
            gamma = gamma + delta
        if g_v:
            delta = tf.layers.dense(variance, units=nodes, activation=tf_get_active(act))
            gamma = gamma + delta

        if b_r:
            delta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())
            beta = beta +delta
        if b_m:
            delta= tf.layers.dense(mean, units=nodes, activation=tf_get_active(act))
            beta = beta +delta
        if b_v:
            delta =  tf.layers.dense(variance, units=nodes, activation=tf_get_active(act))
            beta = beta +delta

    outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_z_vb(inputs, scope):
    info("{def} tf_norm_z_vb() .inputs=%s, scope=%s" % (inputs.shape, scope))
    mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
    outputs = (inputs - mean) / ( (variance + 1e-8) ** (.5) )

    params_shape = inputs.get_shape()[-1:]
    # r##r##relu
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())

        beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())

        # b
        D=tf_shape_s(inputs, -1)
        bin_table=tf.get_variable("%s_var_bin" % scope, [30,D])
        var_bin = tf.cast(tf.log(tf.abs(variance)+1), tf.int32)
        var_bin = tf.reduce_sum(var_bin, axis=tf_shape_len(variance)-1)
        emb_var = tf.nn.embedding_lookup(bin_table, var_bin)
        beta = beta + emb_var

        outputs =  outputs * gamma + beta

    return  outputs

def tf_norm_zw(inputs, scope, vec=False, mean_mode="", var_mode=""):
    scope=tf_norm_name(scope)
    epsilon=1e-8
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
        params_shape = inputs.get_shape()[-1:]
        if vec:
            shapes=[1]
        else:
            shapes=params_shape
        if mean_mode=="add":
            gamma = tf.get_variable("%s_gamma" % scope, shapes, initializer=tf.zeros_initializer())
            mean     = mean+gamma
        elif mean_mode=="mul":
            gamma = tf.get_variable("%s_gamma" % scope, shapes, initializer=tf.ones_initializer())
            mean     = mean*gamma
        # else:
        #     gamma=None

        if var_mode=="add":
            beta  = tf.get_variable("%s_beta" % scope,  shapes, initializer=tf.zeros_initializer())
            variance = variance+tf.nn.relu(beta)
        elif var_mode=="mul":
            beta  = tf.get_variable("%s_beta" % scope,  shapes, initializer=tf.ones_initializer())
            variance = variance*(tf.nn.relu(beta)+ epsilon)
        # else:
        #     beta=None

    z = (inputs - mean) / ( (variance + epsilon) ** (.5) )
    info("{def} tf_norm_zw.inputs=%s, scope=%s, vec/add_mean/add_var=%s_%s_%s" % (
                            inputs.shape, scope, vec, mean_mode, var_mode))

    return z

def tf_norm_ss(inputs, scope, ext_param=False):
    info("{def} tf_norm_ss.inputs=%s, scope=%s, ext_param=%s" % (inputs.shape, scope, ext_param))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        outputs =  inputs
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  outputs * gamma + beta
    return  outputs

def tf_norm_ln_dense(inputs, scope):
    info("{def} tf_norm_ln_dense.inputs=%s, scope=%s" % (inputs.shape, scope))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        outputs =  tf_z(inputs)
        # [B, F, D] *[D,D] => [B, F, D]
        # [B, D] *[D,D]    => [B, D]
        outputs = tf.layers.dense(outputs, units=tf_shape_s(inputs, -1), activation=None,use_bias=True)
    return  outputs

def tf_norm_partner(inputs, scope, all_bit=False):
    info("{def} tf_norm_partner.inputs=%s, scope=%s, all_bit=%s" % (inputs.shape, scope, all_bit))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        if all_bit:
            params_shape = inputs.get_shape()
            gamma = tf.get_variable("%s_all_partner" % scope, params_shape
                                    # , initializer=tf.ones_initializer()
                                    )
            outputs =  inputs * gamma
        else:
            params_shape = inputs.get_shape()[-1:]
            gamma = tf.get_variable("%s_last_partner" % scope, params_shape
                                    # , v_mminitializer=tf.ones_initializer()
                                    )
            outputs =  inputs * gamma

    return  outputs

#************************************************************************

def group_norm(inputs, scope, G=5, z_shift=True):
    info("{def} group_norm(scope=%s, shape=%s, G=%s, z_shift=%s) ****" %(scope, inputs.shape, G, z_shift))

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        params_shape = inputs.get_shape()[-1:]

        if tf_shape_len(inputs)==3:
            B=tf_shape_d(inputs,0)
            F=tf_shape_s(inputs,1)
            D=tf_shape_s(inputs,2)
            inputs = tf.reshape(inputs, [B, F, G, D//G])
            z = tf_z(inputs, z_shift=z_shift)
            z = tf.reshape(z, [B, F, D])
        else:
            B=tf_shape_d(inputs,0)
            D=tf_shape_s(inputs,1)
            inputs = tf.reshape(inputs, [B, G, D//G])
            z = tf_z(inputs, z_shift=z_shift)
            z = tf.reshape(z, [B, D])

        gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  z * gamma + beta

        return  outputs

def tf_norm_z_group(inputs, scope, G=2, z_shift=True):
    info("{def} tf_norm_z_group(scope=%s, shape=%s, G=%s, z_shift=%s) ****" %(scope, inputs.shape, G, z_shift))

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        epsilon=1e-8
        params_shape = inputs.get_shape()[-1:]

        if tf_shape_len(inputs)==3:
            B=tf_shape_d(inputs,0)
            F=tf_shape_s(inputs,1)
            D=tf_shape_s(inputs,2)
            inputs_g = tf.reshape(inputs, [B, F, G, D//G])
            mean, variance = tf.nn.moments(inputs_g, [-1], keep_dims=True)
            mean = tf.reduce_mean(mean, axis=2)
            variance = tf.reduce_mean(variance, axis=2)
            if z_shift:
                inputs = inputs - mean
            z = inputs / ( (variance + epsilon) ** (.5) )
        else:
            B=tf_shape_d(inputs,0)
            D=tf_shape_s(inputs,1)
            inputs_g = tf.reshape(inputs, [B, G, D//G])
            mean, variance = tf.nn.moments(inputs_g, [-1], keep_dims=True)
            mean = tf.reduce_mean(mean, axis=1)
            variance = tf.reduce_mean(variance, axis=1)
            if z_shift:
                inputs = inputs - mean
            z = inputs / ( (variance + epsilon) ** (.5) )

        gamma = tf.get_variable("%s_g_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_g_beta" % scope, params_shape, initializer=tf.zeros_initializer())
        outputs =  z * gamma + beta

        return  outputs

def group_norm_ls(inputs, scope, G_def=""):
    G_def=G_def.replace("lngs", "")
    # G_def=2-4-inner
    parts=G_def.split("-")
    G_ls=[int(g) for g in parts[:-1]]
    inner_share=parts[-1]=="inner"

    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        params_shape = inputs.get_shape()[-1:]

        B=tf_shape_d(inputs,0)
        F=tf_shape_s(inputs,1)
        D=tf_shape_s(inputs,2)
        if inner_share:
            z_ls=[]
            for G in G_ls:
                info("{def} group_norm(scope=%s, shape=%s, G=%s) INNER ****" %(scope, inputs.shape, G))
                inputs_ = tf.reshape(inputs, [B, F, G, D//G])
                z = tf_z(inputs_)
                z = tf.reshape(z, [B, F, D])
                gamma = tf.get_variable("%s_g%s_gamma" % (scope, G), params_shape, initializer=tf.ones_initializer())
                beta= tf.get_variable("%s_g%s_beta" % (scope, G), params_shape, initializer=tf.zeros_initializer())
                z =  z * gamma + beta
                z_ls.append(z)
            outputs=tf.reduce_sum(tf.stack(z_ls, axis=3), axis=3)
        else:
            z_ls=[]
            for G in G_ls:
                info("{def} group_norm(scope=%s, shape=%s, G=%s) SHARE ****" %(scope, inputs.shape, G))
                inputs_ = tf.reshape(inputs, [B, F, G, D//G])
                z = tf_z(inputs_)
                z = tf.reshape(z, [B, F, D])
                z_ls.append(z)
            z=tf.reduce_sum(tf.stack(z_ls, axis=3), axis=3)
            gamma = tf.get_variable("%s_gALL_gamma" % scope, params_shape, initializer=tf.ones_initializer())
            beta= tf.get_variable("%s_gALL_beta" % scope, params_shape, initializer=tf.zeros_initializer())
            outputs =  z * gamma + beta

        return  outputs
def ln_share_l(inputs, scope, degree=0.1):
    params_shape = inputs.get_shape()[-1:]
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        degree=float(degree)
        D=tf_shape_s(inputs, -1)
        if degree>0:
            leaky_w=[1- degree*m*1.0/D for m in range(D)]
        else:
            leaky_w= tf.get_variable("%s_leaky_w" % scope, params_shape, initializer=tf.ones_initializer())
        info("{def} ln_share_l(scope=%s, shape=%s, leaky_w=%s) ****" %(scope, inputs.shape, leaky_w))
        inputs=inputs*leaky_w
        z = tf_z(inputs)

        gamma = tf.get_variable("%s_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta= tf.get_variable("%s_beta" % scope, params_shape, initializer=tf.zeros_initializer())

    return gamma * z + beta

def ln_share_a(inputs, scope):
    info("{def} ln_share_a(scope=%s, shape=%s) ****" %(scope, inputs.shape))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        B=tf_shape_d(inputs,0)
        F=tf_shape_s(inputs,1)
        D=tf_shape_s(inputs,2)

        inputs = tf.reshape(inputs, [B, F*D])
        z = tf_z(inputs)
        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_f_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta  = tf.get_variable("%s_f_beta"  % scope, params_shape, initializer=tf.zeros_initializer())
        z =  z * gamma + beta

        z = tf.reshape(z, [B, F, D])

        return  z

def ln_c(inputs, scope, mode=""):
    info("{def} ln_c(scope=%s, shape=%s mode=%s) ****" %(scope, inputs.shape, mode))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        B=tf_shape_d(inputs,0)
        F=tf_shape_s(inputs,1)
        D=tf_shape_s(inputs,2)

        center=tf.reduce_mean(inputs, axis=1)
        center=tf.tile(tf.expand_dims(center, 1), [1, F, 1])

        epsilon=1e-8
        if mode=="cc":
            mean, variance = tf.nn.moments(center, [-1], keep_dims=True)
            z = (inputs - mean) / ( (variance + epsilon) ** (.5) )
        elif mode=="ci":
            mean, variance = tf.nn.moments((center+inputs)/2.0, [-1], keep_dims=True)
            z = (inputs - mean) / ( (variance + epsilon) ** (.5) )

        params_shape = inputs.get_shape()[-1:]
        gamma = tf.get_variable("%s_f_gamma" % scope, params_shape, initializer=tf.ones_initializer())
        beta  = tf.get_variable("%s_f_beta"  % scope, params_shape, initializer=tf.zeros_initializer())
        z =  z * gamma + beta

        z = tf.reshape(z, [B, F, D])

        return  z

def ln_cc(inputs, scope):
    return ln_c(inputs, scope, mode="cc")

def ln_ci(inputs, scope):
    return ln_c(inputs, scope, mode="ci")

def ln_share_m_f(inputs, scope):
    info("{def} ln_share_m_f(scope=%s, shape=%s) ****" %(scope, inputs.shape))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        ouputs = tf.transpose(inputs, [0, 2, 1])
        ouputs = ln_share(ouputs, scope+"_Mf")
        ouputs = tf.transpose(ouputs, [0, 2, 1])

        return  ouputs

def ln_share_m_df(inputs, scope):
    info("{def} ln_share_m_df(scope=%s, shape=%s) ****" %(scope, inputs.shape))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        ouputs = ln_share(inputs, scope+"_Md")

        ouputs = tf.transpose(ouputs, [0, 2, 1])
        ouputs = ln_share(ouputs, scope+"_Mf")
        ouputs = tf.transpose(ouputs, [0, 2, 1])

        return  ouputs

def ln_share_m_fd(inputs, scope):
    info("{def} ln_share_m_fd(scope=%s, shape=%s) ****" %(scope, inputs.shape))
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

        ouputs = tf.transpose(inputs, [0, 2, 1])
        ouputs = ln_share(ouputs, scope+"_Mf")
        ouputs = tf.transpose(ouputs, [0, 2, 1])

        ouputs = ln_share(ouputs, scope+"_Md")

        return  ouputs

def layer_norm(inputs, scope=None, epsilon=1e-8, reuse=None, ln_params=None, beta_w=None):
    '''Applies layer normalization. See https://arxiv.org/abs/1607.06450.
    inputs: A tensor with 2 or more dimensions, where the first dimension has `batch_size`.
    epsilon: A floating number. A very small number for preventing ZeroDivision Error.
    Returns:
      A tensor with the same shape and data dtype as `inputs`.
      对于输入[B, F, D], norm针对最后一个维度vec.
      超参beta, gamma 形状都是[D].
    '''
    with tf.variable_scope(scope, reuse=reuse):
        inputs_shape = inputs.get_shape()
        params_shape = inputs_shape[-1:]
        info("{def}layer_norm.params_shape:%s, beta_w=%s" % (params_shape, beta_w))

        mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
        beta= tf.Variable(tf.zeros(params_shape))
        gamma = tf.Variable(tf.ones(params_shape))
        if beta_w is not None and beta_w!=1:
            beta*=beta_w
        # beta= tf.get_variable("beta", params_shape, initializer=tf.zeros_initializer())
        # gamma = tf.get_variable("gamma", params_shape, initializer=tf.ones_initializer())
        normalized = (inputs - mean) / ( (variance + epsilon) ** (.5) )

        outputs = gamma * normalized + beta

        if ln_params is not None:
            ln_params["%s_beta" % scope ]=beta
            ln_params["%s_gamma" % scope]=gamma

    return outputs

def layer_norm_share(inputs, scope, epsilon=1e-8):
    '''Applies layer normalization. See https://arxiv.org/abs/1607.06450.
    inputs: A tensor with 2 or more dimensions, where the first dimension has `batch_size`.
    epsilon: A floating number. A very small number for preventing ZeroDivision Error.
    Returns:
      A tensor with the same shape and data dtype as `inputs`.
    '''
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        inputs_shape = inputs.get_shape()
        params_shape = inputs_shape[-1:]

        mean, variance = tf.nn.moments(inputs, [-1], keep_dims=True)
        beta= tf.Variable(tf.zeros(params_shape))
        gamma = tf.Variable(tf.ones(params_shape))
        # beta= tf.get_variable("beta", params_shape, initializer=tf.zeros_initializer())
        # gamma = tf.get_variable("gamma", params_shape, initializer=tf.ones_initializer())
        normalized = (inputs - mean) / ( (variance + epsilon) ** (.5) )
        outputs = gamma * normalized + beta

    return outputs

def parse_fc_def_raw(block_def):
    # ff_400-400-400_addnorm_addnorm
    [_,nodes_list_str,hidden_addnorm_def,out_addnorm_def]=block_def.split("_")
    nodes_list = [int(nodes) for nodes in nodes_list_str.split("-") if nodes!=""]
    return nodes_list

def parse_fc_def(block_def):
    # ff_400-400-400_addnorm_addnorm
    [_,nodes_list_str,hidden_addnorm_def,out_addnorm_def]=block_def.split("_")
    nodes_list = [int(nodes) for nodes in nodes_list_str.split("-") if nodes!=""]
    hidden_dim_list=nodes_list[0:-1]
    if len(nodes_list)>0:
        out_dim = nodes_list[-1]
    else:
        out_dim = None
    hidden_addnorm = hidden_addnorm_def=="addnorm"
    out_addnorm = out_addnorm_def=="addnorm"
    return hidden_dim_list,out_dim, hidden_addnorm, out_addnorm
#hidden_dim_list,out_dim, hidden_addnorm, out_addnorm=parse_fc_def(block_def)

def tf_pad(mask, v, spec_v=0, p_v=-2**32+1):
    paddings = tf.ones_like(v)*(p_v)
    v = tf.where(tf.equal(mask, spec_v), paddings, v)
    return v

#*********************
# MLP
#*********************
def tf_get_nodes(nodes_str):
    if nodes_str is None or nodes_str=="" or nodes_str=="0":
        nodes=[]
    else:
        nodes=[int(node) for node in nodes_str.split("-")]
    return nodes

def get_init(init_std, dim):
    info("{mlp} use initializer(%s,%s)" % (init_std, dim))
    if init_std==0:
        spec_init=None
    else:
        spec_init=tf.truncated_normal_initializer(mean=0.0, stddev=init_std/math.sqrt(float(dim)) )
    return spec_init

def tf_fc_simple(name, fc_def, inputs, dropout_keep=1.0, use_bias=True, act_name="relu"):
    layer_nodes=parse_fc_def_raw(fc_def)
    y_deep=tf_dropout(inputs, dropout_keep)
    info("{def}tf_fc_simple.  DNN[%s].input nodes: %s" % (name, y_deep.shape))
    for i in range(len(layer_nodes)):
        y_deep=tf.layers.dense(y_deep, units=layer_nodes[i], use_bias=use_bias, activation=tf_get_active(act_name))
        y_deep = tf_dropout(y_deep, dropout_keep)
        info("{def} tf_fc_simple. DNN[%s].layer nodes[%d]: %s" % (name, i, y_deep.shape))
    return y_deep

def tf_masks(seq, mask_id):
    info("{def} tf_masks(seq=%s, mask_id=%s) ****" % (seq.shape, mask_id))

    mask = tf.cast(tf.not_equal(seq, mask_id), tf.float32)
    mask = tf.expand_dims(mask, axis=2)
    return mask

def tf_ff(embs, ff_type):
    D = tf_shape_s(embs, -1)
    if ff_type=="linear":
        info("{def} tf_ff(%s) ****" % ff_type)
        embs = tf.layers.dense(embs, units=D, activation=None)
    elif ff_type=="MLP":
        info("{def} tf_ff(%s) ****" % ff_type)
        for m in range(3):
            embs = tf.layers.dense(embs, units=D, activation=tf.nn.relu)

    return embs

def pe_agg(inputs, pe,emb_type):
    if emb_type.endswith("mul"):
        return inputs*pe
    elif emb_type.endswith("add"):
        return inputs+pe

def tf_reverse3(inputs):
    info("{def} reverse mat:%s" % inputs)
    F=tf_shape_s(inputs, 1)
    input_ls=[]
    for f in range(F):
        input_ls.append(inputs[:, f, :])
    input_ls.reverse()
    outputs=tf.stack(input_ls, axis=1)
    return outputs

def get_re_idx(num):
    return [num-1-i for  i in range(num)]

def tf_cp1(inputs, cp_num):
    B=tf_shape_d(inputs, 0)
    F=tf_shape_s(inputs, 1)
    D=tf_shape_s(inputs, 2)
    inputs_new=tf.tile(tf.expand_dims(inputs, axis=2), [1,1,cp_num,1])
    inputs_new=tf.reshape(inputs_new,[B, F*cp_num, D])

    return inputs_new


#*********************************************************************
# DNN:
#*********************************************************************
def get_subfields(embs, field_idxs):
    emb_deep=[]
    for i in field_idxs:
        emb_deep.append(tf.reshape(embs[:, i, :], shape=[-1, 1, tf_shape_s(embs, -1)]))
    emb_deep = tf.concat(emb_deep, axis=1)
    return emb_deep
