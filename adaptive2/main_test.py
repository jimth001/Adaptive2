import tensorflow as tf
import sys
sys.path.append("../../../outer_prerank")

from tf_utils.estimator.estimator_tf import EstimatorTF

from tf_utils.model.simple_dnn import MLPModel

from tf_utils.model.a2_domain import DALModel

class HashDNNModel(EstimatorTF):

    def user_conf_define(self):
        self.set_user_name('yunli')
        self.set_task_name('dsp_prerank_ltr_yunli_distill')
        self.conf_in_code.train.base_lr = 0.01
        self.conf_in_code.train_feature_file = '../datasets/user_behavior/feature.txt'
        # self.conf_in_code.train.train_file = '../datasets/user_behavior/ub_cvr_1000_1.txt'
        self.conf_in_code.train.train_file = '/work/paper/da_2024/data/ub/train.txt'
        self.conf_in_code.train.reset_global_step = True
        self.conf_in_code.train.batch_size = 4096
        self.conf_in_code.train.data_group_by_key = 'raw_id'
        self.conf_in_code.train.strict_batch_size = True
        self.conf_in_code.train.is_train = True
        self.conf_in_code.infer_feature_file = './infer_feature'
        self.conf_in_code.feature.seq_aggr_type = 'sum'
        self.conf_in_code.debug = 1
        self.conf_in_code.log_file_path = '../../offline_analysis/res/estimator_tf_test.txt'
        self.conf_in_code.model_save_path = '../../offline_analysis/res/saved_models/'
        self.exp_distill()

    def exp_distill(self):
        # 定义multi-model的总emb dim
        self.conf_in_code.feature.emb_total_dim = 16
        # self.regist_model(model_class=MLPModel, model_name='model_2048_bd',
        #                   model_conf=self.scaling_model_conf_new([2048, 2048, 2048, 2048, 1]),
        #                   emb_idx_region=None)
        # self.regist_loss(name='L_1024_0_no_share', loss_func=self.arf_loss_func,
        #                  ref_model_names={'model_2048_bd': 0})
        # self.conf_in_code.main_loss_name = 'L_1024_0_no_share'
        # self.conf_in_code.main_model_name = 'model_2048_bd'
        self.regist_model(model_class=DALModel, model_name='model_da_lora',
                          model_conf=self.da_lora_model_conf(),
                          emb_idx_region=None)
        self.regist_loss(name='L_da_lora', loss_func=self.arf_loss_func,
                         ref_model_names={'model_da_lora': 0})
        self.conf_in_code.main_loss_name = 'L_da_lora'
        self.conf_in_code.main_model_name = 'model_da_lora'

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
        model_conf.dnn_net_size = [1024,256,256,256,1]
        # model_conf.activation = ['prelu', 'prelu', 'prelu', 'prelu', None]
        # model_conf.use_bias = [True, True, True, True, True]
        # vavae_conf
        model_conf.da_version = 'v1'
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
        # loss = tf.reduce_sum(tf.keras.losses.binary_crossentropy(y_true=tf.reshape(label,[-1]), y_pred=tf.reshape(logits,[-1]),from_logits=True))
        loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=label_for_auc, logits=logit_for_auc))
        self.hook_inputs_helper.regist_hook_input_info('ce_loss', loss, loss_name)
        # print('loss is {}'.format(loss))
        auc = tf.metrics.auc(label_for_auc, tf.nn.sigmoid(logit_for_auc))
        self.hook_inputs_helper.regist_hook_input_info('auc', auc, loss_name)
        main_loss = loss
        if 'extend_train_loss' in model_outputs[0]:
            for name, ext_loss in model_outputs[0]['extend_train_loss']:
                main_loss += ext_loss
            # self.hook_inputs_helper.regist_hook_input_info('loss_added', main_loss, loss_name)
        if 'extend_loss' in model_outputs[0]:
                for name, ext_loss in model_outputs[0]['extend_loss']:
                    self.hook_inputs_helper.regist_hook_input_info(name+'_'+loss_name, ext_loss) 
        acc = auc
        self.hook_inputs_helper.regist_hook_input_info('loss_final', main_loss, loss_name)
        return main_loss, acc
    
        


m = HashDNNModel()
m.start_train(max_epochs=10)
