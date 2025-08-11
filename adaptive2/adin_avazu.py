import tensorflow as tf
import sys
import os
sys.path.append("../../../outer_prerank")

from tf_utils.estimator.estimator_tf import EstimatorTF

from tf_utils.model.simple_dnn import MLPModel

from tf_utils.model.a2_domain import DALPUBModel, PEPModel, MMOEModel, PLEModel
from tf_utils.model.featured_domain import ADINModel

class HashDNNModel(EstimatorTF):

    def __init__(self,
                 feature_file='../datasets/user_behavior/feature.txt',
                 train_file='/work/paper/da_2024/data/ub/train_same_user.txt',
                 test_file='/work/paper/da_2024/data/ub/test_same_user.txt',
                 log_file_path='../../offline_analysis/res/estimator_tf_test.txt',
                 model_save_path='../../offline_analysis/res/saved_models/',
                 base_lr=0.01,
                 batch_size = 1024,
                 max_epochs = 10,
                 shuffle=False):

        print("HashDNNModel.init( feature_file=%s, train_file=%s, test_file=%s, log_file_path=%s, model_save_path=%s, base_lr=%s,batch_size=%s, max_epochs=%s)" %(
                        feature_file, train_file, test_file, log_file_path, model_save_path, base_lr,batch_size, max_epochs))
        self.is_train = True
        self.train_feature_file = feature_file
        self.infer_feature_file = feature_file
        self.train_file = train_file
        self.test_file = test_file
        self.log_file_path = log_file_path
        self.model_save_path = model_save_path
        self.base_lr = base_lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.shuffle=shuffle

        super().__init__()

    def user_conf_define(self):
        self.set_user_name('swx')
        self.set_task_name('dsp_prerank_cvr_avazu_swx')
        self.conf_in_code.train.base_lr = self.base_lr
        self.conf_in_code.train_feature_file = self.train_feature_file
        self.conf_in_code.infer_feature_file = self.train_feature_file
        # self.conf_in_code.train.train_file = '../datasets/user_behavior/ub_cvr_1000_1.txt'
        self.conf_in_code.train.train_file = self.train_file
        self.conf_in_code.train.test_file = self.train_file
        self.conf_in_code.train.reset_global_step = True
        self.conf_in_code.train.batch_size = self.batch_size
        self.conf_in_code.train.data_group_by_key = 'raw_id'
        self.conf_in_code.train.strict_batch_size = True
        self.conf_in_code.train.is_train = True
        self.conf_in_code.feature.seq_aggr_type = 'sum'
        self.conf_in_code.debug = 1
        self.conf_in_code.log_file_path = self.log_file_path
        self.conf_in_code.model_save_path = self.model_save_path
        self.conf_in_code.train.is_train_pl = tf.placeholder(shape=(),dtype=tf.int32)
        self.conf_in_code.train.global_step_pl = tf.placeholder(shape=(),dtype=tf.int32)
        self.exp_distill()

    def exp_distill(self):
        # 定义multi-model的总emb dim
        self.conf_in_code.feature.emb_total_dim = 16

        # a2
        # self.regist_model(model_class=DALPUBModel, model_name='model_da_lora',
        #                   model_conf=self.da_lora_model_conf(),
        #                   emb_idx_region=None)
        # self.regist_loss(name='L_da_lora', loss_func=self.arf_loss_func,
        #                  ref_model_names={'model_da_lora': 0})
        # self.conf_in_code.main_loss_name = 'L_da_lora'
        # self.conf_in_code.main_model_name = 'model_da_lora'

        # base
        # self.regist_model(model_class=MLPModel, model_name='model_base',
        #                     # model_conf=self.scaling_model_conf_new([1024, 256, 256, 256, 1]),
        #                     model_conf=self.scaling_model_conf_new([512, 128, 128, 128, 1]),
        #                     emb_idx_region=None)
        # self.regist_loss(name='L_base', loss_func=self.arf_loss_func,
        #                     ref_model_names={'model_base': 0})
        # self.conf_in_code.main_loss_name = 'L_base'
        # self.conf_in_code.main_model_name = 'model_base'

        # a1
        # self.regist_model(model_class=DALPUBModel, model_name='model_a1',
        #                   model_conf=self.a1_model_conf(),
        #                   emb_idx_region=None)
        # self.regist_loss(name='L_a1', loss_func=self.arf_loss_func,
        #                   ref_model_names={'model_a1': 0})
        # self.conf_in_code.main_loss_name = 'L_a1'
        # self.conf_in_code.main_model_name = 'model_a1'

        # adin
        self.regist_model(model_class=ADINModel, model_name='model_adin',
                          model_conf=self.adin_model_conf(),
                          emb_idx_region=None)
        self.regist_loss(name='L_adin', loss_func=self.arf_loss_func,
                          ref_model_names={'model_adin': 0})
        self.conf_in_code.main_loss_name = 'L_adin'
        self.conf_in_code.main_model_name = 'model_adin'

        # mmoe
        # self.regist_model(model_class=MMOEModel, model_name='model_mmoe',
        #                   model_conf=self.mmoe_model_conf(),
        #                   emb_idx_region=None)
        # self.regist_loss(name='L_mmoe', loss_func=self.arf_loss_func,
        #                   ref_model_names={'model_mmoe': 0})
        # self.conf_in_code.main_loss_name = 'L_mmoe'
        # self.conf_in_code.main_model_name = 'model_mmoe'

        # ple
        # self.regist_model(model_class=PLEModel, model_name='model_ple',
        #                   model_conf=self.ple_model_conf(),
        #                   emb_idx_region=None)
        # self.regist_loss(name='L_ple', loss_func=self.arf_loss_func,
        #                   ref_model_names={'model_ple': 0})
        # self.conf_in_code.main_loss_name = 'L_ple'
        # self.conf_in_code.main_model_name = 'model_ple'

        # pep
        # self.regist_model(model_class=PEPModel, model_name='model_pep',
        #                   model_conf=self.pep_model_conf(),
        #                   emb_idx_region=None)
        # self.regist_loss(name='L_pep', loss_func=self.arf_loss_func,
        #                   ref_model_names={'model_pep': 0})
        # self.conf_in_code.main_loss_name = 'L_pep'
        # self.conf_in_code.main_model_name = 'model_pep'



        
    def scaling_model_conf_new(self, dnn_net_size):
        # 训练时模型配置：
        model_conf = type('', (), {})()
        model_conf.use_residual = False
        model_conf.dnn_net_size = dnn_net_size
        model_conf.dense_use_bn = True
        model_conf.dense_use_ln = False
        model_conf.emb_use_bn = True
        model_conf.emb_use_ln = False
        # model_conf.emb_idx_region = [emb_dim*model_id,emb_dim]
        model_conf.active_type = 'prelu'
        # 模型生成meta配置：
        model_conf.user_sparse_input_name = "user_sparse_input"
        model_conf.user_dense_input_name = "user_dense_input"
        model_conf.item_nn_input_name = "item_nn_input_0"
        model_conf.item_nn_size = 1024
        model_conf.all_feature_input_name = "all_feature_input"
        return model_conf

    def da_lora_model_conf(self):
        '''
        vqvae聚类，每个类别产一个specific tower，tower的参数矩阵用lora的形式分解
        (16,64)
        '''
        # 训练时模型配置：
        model_conf = type('', (), {})()
        model_conf.use_residual = False
        model_conf.dense_use_bn = True
        model_conf.dense_use_ln = False
        model_conf.emb_use_bn = True
        model_conf.emb_use_ln = False
        model_conf.active_type = 'prelu'
        # model_conf.dnn_net_size = [1024,256,256,256,1]
        model_conf.dnn_net_size = [512,128,128,128,1]
        # model_conf.activation = ['prelu', 'prelu', 'prelu', 'prelu', None]
        # model_conf.use_bias = [True, True, True, True, True]
        # vavae_conf
        model_conf.da_version = 'v2'
        model_conf.vqvae_dim = 64
        model_conf.vqvae_codebook_size = 16
        model_conf.vqvae_commitment_cost = 0.25
        model_conf.vqvae_encoder_conf = {'dnn_net_size': [256, 128, model_conf.vqvae_dim],
                                             'activation': ['selu', 'selu', None],
                                             'use_bias': [True, True, True],
                                             'flatten': True,
                                             'input_ln': True,
                                             'use_residual': True,
                                             "input_size": -1}
        model_conf.vqvae_decoder_conf = {'dnn_net_size': [128, 256, -1],
                                             'activation': ['selu', 'selu', None],
                                             'use_bias': [True, True, True],
                                             'flatten': True,
                                             'input_ln': True,
                                             'use_residual': True,
                                             "input_size": model_conf.vqvae_dim}
        # lora_conf

        # 模型生成meta配置：
        model_conf.user_sparse_feature_size = 1472
        model_conf.user_dense_feature_size = 304
        model_conf.user_sparse_input_name = "user_sparse_input"
        model_conf.user_dense_input_name = "user_dense_input"
        model_conf.item_nn_input_name = "item_nn_input_0"
        model_conf.item_nn_size = 1024
        model_conf.all_feature_input_name = "all_feature_input"
        return model_conf

    def a1_model_conf(self):
        # 训练时模型配置：
        model_conf = type('', (), {})()
        model_conf.use_residual = False
        model_conf.dense_use_bn = True
        model_conf.dense_use_ln = False
        model_conf.emb_use_bn = True
        model_conf.emb_use_ln = False
        model_conf.active_type = 'prelu'
        # model_conf.dnn_net_size = [1024,256,256,256,1]
        model_conf.dnn_net_size = [512,128,128,128,1]

        model_conf.da_version = 'v1'
        model_conf.extend_feature_keys = ['page_idx']
        model_conf.vqvae_dim = 64
        model_conf.vqvae_codebook_size = 16
        model_conf.vqvae_commitment_cost = 0.25
        model_conf.vqvae_encoder_conf = {'dnn_net_size': [256, 128, model_conf.vqvae_dim],
                                             'activation': ['selu', 'selu', None],
                                             'use_bias': [True, True, True],
                                             'flatten': True,
                                             'input_ln': True,
                                             'use_residual': True,
                                             "input_size": -1}
        model_conf.vqvae_decoder_conf = {'dnn_net_size': [128, 256, -1],
                                             'activation': ['selu', 'selu', None],
                                             'use_bias': [True, True, True],
                                             'flatten': True,
                                             'input_ln': True,
                                             'use_residual': True,
                                             "input_size": model_conf.vqvae_dim}
        
        # 模型生成meta配置：
        model_conf.user_sparse_feature_size = 1472
        model_conf.user_dense_feature_size = 304
        model_conf.user_sparse_input_name = "user_sparse_input"
        model_conf.user_dense_input_name = "user_dense_input"
        model_conf.item_nn_input_name = "item_nn_input_0"
        model_conf.item_nn_size = 1024
        model_conf.all_feature_input_name = "all_feature_input"
        return model_conf
    
    def adin_model_conf(self):
        # 训练时模型配置：
        model_conf = type('', (), {})()
        model_conf.use_residual = False
        model_conf.dense_use_bn = True
        model_conf.dense_use_ln = False
        model_conf.emb_use_bn = True
        model_conf.emb_use_ln = False
        model_conf.active_type = 'prelu'

        model_conf.extend_feature_keys = ['page_idx']
        # model_conf.first_layer_size = 1024
        model_conf.first_layer_size = 512
        model_conf.adin_conf = {
            # 'dnn_net_size': [180,180,180],
            'dnn_net_size': [90,90,90],
            'activation': ['prelu','prelu','prelu'],
            'use_bias': [True, True, True],
            'input_bn': True,
            'input_ln': False,
            'flatten': False,
        }
        model_conf.final_layer_size = 1

        # 模型生成meta配置：
        model_conf.user_sparse_feature_size = 1472
        model_conf.user_dense_feature_size = 304
        model_conf.user_sparse_input_name = "user_sparse_input"
        model_conf.user_dense_input_name = "user_dense_input"
        model_conf.item_nn_input_name = "item_nn_input_0"
        model_conf.item_nn_size = 1024
        model_conf.all_feature_input_name = "all_feature_input"
        return model_conf
    
    def mmoe_model_conf(self):
        # 训练时模型配置：
        model_conf = type('', (), {})()
        model_conf.use_residual = False
        # model_conf.dnn_net_size = [1024, 128, 128, 128, 1]
        model_conf.dnn_net_size = [512, 64, 64, 64, 1]
        model_conf.dense_use_bn = True
        model_conf.dense_use_ln = False
        model_conf.emb_use_bn = True
        model_conf.emb_use_ln = False
        model_conf.active_type = 'prelu'
        model_conf.moe_expert_conf = {'dnn_net_size': [64,64,64],
                                    #   'dnn_net_size': [128, 128, 128],
                                      'activation': ['prelu', 'prelu', None],
                                      'use_bias': [True, True, True],
                                      'use_bn': [True, True, True],
                                      'flatten': False,
                                      'expert_num': 4,
                                    }
        model_conf.moe_gate_conf = {'activation': ['prelu','softmax'],
                                    'use_bias': [True, True],
                                    'flatten': False,
                                    }
        # 模型生成meta配置：
        model_conf.user_sparse_feature_size = 1472
        model_conf.user_dense_feature_size = 304
        model_conf.user_sparse_input_name = "user_sparse_input"
        model_conf.user_dense_input_name = "user_dense_input"
        model_conf.item_nn_input_name = "item_nn_input_0"
        model_conf.item_nn_size = 1024
        model_conf.all_feature_input_name = "all_feature_input"
        return model_conf

    def ple_model_conf(self):
        # 训练时模型配置：
        model_conf = type('', (), {})()
        model_conf.use_residual = False
        # model_conf.dnn_net_size = [1024, 128, 128, 128, 1]
        model_conf.dnn_net_size = [512, 64, 64, 64, 1]
        model_conf.dense_use_bn = True
        model_conf.dense_use_ln = False
        model_conf.emb_use_bn = True
        model_conf.emb_use_ln = False
        model_conf.active_type = 'prelu'
        model_conf.num_layers = 3
        model_conf.ple_expert_conf = {'dnn_net_size': [64],
                                    #   'dnn_net_size': [128],
                                        'activation': ['prelu'],
                                        'use_bias': [True],
                                        'flatten': False,
                                        'expert_num': 4,
                                    }
        model_conf.ple_gate_conf = {'activation': ['prelu','softmax'],
                                    'use_bias': [True, True],
                                    'flatten': False,
                                    }
        # 模型生成meta配置：
        model_conf.user_sparse_feature_size = 1472
        model_conf.user_dense_feature_size = 304
        model_conf.user_sparse_input_name = "user_sparse_input"
        model_conf.user_dense_input_name = "user_dense_input"
        model_conf.item_nn_input_name = "item_nn_input_0"
        model_conf.item_nn_size = 1024
        model_conf.all_feature_input_name = "all_feature_input"
        return model_conf
    
    def pep_model_conf(self):
        # 训练时模型配置：
        model_conf = type('', (), {})()
        model_conf.use_residual = False
        model_conf.dense_use_bn = True
        model_conf.dense_use_ln = False
        model_conf.emb_use_bn = True
        model_conf.emb_use_ln = False
        model_conf.active_type = 'prelu'

        model_conf.extend_feature_keys = ['page_idx']
        # model_conf.dnn_net_size = [1024, 180, 180, 180, 1]
        model_conf.dnn_net_size = [512, 90, 90, 90, 1]
        
        # model_conf.first_layer_size = 1024
        model_conf.first_layer_size = 512
        model_conf.pep_conf = {'dnn_net_size': [90,90,90],
                            #    'dnn_net_size': [180,180,180],
                                'act': ['prelu', 'prelu', 'prelu'],
                                'use_bias': [True, True, True],
                            }
        model_conf.final_layer_size = 1
        # 模型生成meta配置：
        model_conf.user_sparse_feature_size = 1472
        model_conf.user_dense_feature_size = 304
        model_conf.user_sparse_input_name = "user_sparse_input"
        model_conf.user_dense_input_name = "user_dense_input"
        model_conf.item_nn_input_name = "item_nn_input_0"
        model_conf.item_nn_size = 1024
        model_conf.all_feature_input_name = "all_feature_input"
        return model_conf
    
    def arf_loss_func(self, label_infos, model_outputs, with_acc, loss_name):
        max_sample_num = 8
        # pv, bid, labels = label_infos['pv'], label_infos['norm_bid'], label_infos['norm_labels']
        # print(model_outputs[0])
        logits = model_outputs[0]['logits']
        self.hook_inputs_helper.regist_hook_input_info('logits', logits, loss_name)
        label = self.kai_inputs['label']
        # group = self.kai_inputs['UserId']
        # print('group is {}'.format(group))
        # self.hook_inputs_helper.regist_hook_input_info('group', group, loss_name)
        self.hook_inputs_helper.regist_hook_input_info('label', label, loss_name)
        logit_for_auc = tf.reshape(logits, [-1])
        label_for_auc = tf.reshape(label, [-1])
        # logit_for_auc = tf.nn.sigmoid(logit_for_auc)
        # loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true=label_for_auc, y_pred=logit_for_auc, from_logits=False))
        # if loss_name != 'L_da_lora' and loss_name != 'L_base':
        # log_max = tf.reduce_max(logit_for_auc)
        # log_min = tf.reduce_min(logit_for_auc)
        # logit_for_auc = 80*(logit_for_auc - log_min) / (log_max - log_min) - 80 # logit_for_auc in [-80, 80]
        # loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true=label_for_auc, y_pred=logit_for_auc, from_logits=True))
        # loss = tf.reduce_sum(tf.keras.losses.binary_crossentropy(y_true=tf.reshape(label,[-1]), y_pred=tf.reshape(logits,[-1]),from_logits=True))
        # else:
        loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=label_for_auc, logits=logit_for_auc))
        self.hook_inputs_helper.regist_hook_input_info('ce_loss', loss, loss_name)
        # print('loss is {}'.format(loss))
        auc = tf.metrics.auc(label_for_auc, tf.nn.sigmoid(logit_for_auc))
        # print('auc is {}'.format(auc))
        self.hook_inputs_helper.regist_hook_input_info('auc', auc, loss_name)
        main_loss = loss
        global_step = model_outputs[0]['global_step']
        global_step = tf.cast(global_step, tf.float32)
        if 'extend_train_loss' in model_outputs[0]:
            for name, ext_loss in model_outputs[0]['extend_train_loss']:
                main_loss += ext_loss * tf.minimum(0.01* global_step, 1.0) *0.01
            # self.hook_inputs_helper.regist_hook_input_info('loss_added', main_loss, loss_name)
        if 'extend_loss' in model_outputs[0]:
                for name, ext_loss in model_outputs[0]['extend_loss']:
                    self.hook_inputs_helper.regist_hook_input_info(name+'_'+loss_name, ext_loss) 
        acc = auc
        self.hook_inputs_helper.regist_hook_input_info('loss_final', main_loss, loss_name)
        return main_loss, acc
    
    def user_parsed_kai_inputs(self, kai_inputs):
        if 'Banner' in self.kai_inputs.keys():
            print("DEBUG_DA. user_parsed_kai_inputs Banner")
            kai_inputs['page_idx'] = self.kai_inputs['Banner']
            self.hook_inputs_helper.regist_hook_input_info('page_idx', kai_inputs['page_idx'])
# k1=v1&k2=v2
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

def parse_params(default_txt = ""):
    if len(sys.argv)>1:
        txt = sys.argv[1]
    else:
        txt = default_txt
    print("parse_params cmd=",sys.argv)
    params=str_to_params(txt, default_v={})
    for k,v in params.items():
        print("{def} ******parse_params[%s]=%s" % (k, v))
    if params.get("gpu", "")!="":
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = params["gpu"]
        print('{def} ****** set GPU='+params["gpu"])

    return params

if __name__=="__main__":
    tf.set_random_seed(1024)

    # 1. 解析参数(通过命令行传入)
    params = parse_params()

    m = HashDNNModel(
         params.get("feature_file", "../datasets/avazu/feature.txt"),
         params.get("train_file", '../datasets/avazu/example.txt'),
         params.get("test_file", '../datasets/avazu/example.txt'),
         params.get("log_file_path", '../../offline_analysis/res/estimator_tf_test.txt'),
         params.get("model_save_path", '../../offline_analysis/res/saved_models/avazu/'),
         float(params.get("base_lr", 0.01)),
         int(params.get("batch_size", 4)),
         int(params.get("max_epochs", 1)),
         params.get("shuffle")=="T")

    print("{def} is_train=%s"%m.is_train)
    #  执行训练和测试
    # m.start_train(max_epochs=m.max_epochs)
    if m.max_epochs == 1 and os.path.exists(m.model_save_path+'checkpoint'):
        print('manual test')
        m.start_test_manual(m.max_epochs)
    else:
        m.start_train(max_epochs=m.max_epochs)
