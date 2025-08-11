# 训练

cd /work/paper/da_2024/phoenix/outer_prerank/public_exp/adaptive2
nohup python run.py "max_epochs=5&base_lr=0.01&batch_size=128&gpu=1&train_file=/work/paper/da_2024/data/ub/train.txt&test_file=/work/paper/da_2024/data/ub/test.txt&feature_file=../datasets/user_behavior/feature.txt&model_save_path=../../offline_analysis/res/ub__da1/" > ub_train.log &

nohup python ub_run.py "max_epochs=5&base_lr=0.01&batch_size=1024&gpu=1&train_file=/work/paper/da_2024/data/ub/train_same_user.txt&test_file=/work/paper/da_2024/data/ub/test_same_user.txt&feature_file=../datasets/user_behavior/feature.txt&model_save_path=../../offline_analysis/res/ub_test/" > ub_train_0515.log &

nohup python ccp_run.py "max_epochs=5&base_lr=0.01&batch_size=1024&gpu=1&train_file=/work/paper/da_2024/data/ccp/ccp_train_ctr.txt&test_file=/work/paper/da_2024/data/ccp/ccp_test_ctr.txt&feature_file=../datasets/ccp/feature.txt&model_save_path=../../offline_analysis/res/ccp_test/" > ccp_train_0516.log &

nohup python avazu_run.py "max_epochs=1&base_lr=0.01&batch_size=1024&gpu=1&train_file=/work/paper/da_2024/data/avazu/train.txt&test_file=/work/paper/da_2024/data/avazu/test.txt&feature_file=../datasets/avazu/feature.txt&model_save_path=../../offline_analysis/res/avazu_test/" > avazu_train_0517.log &

train on 单机测试kai model=a1 quit

/share/ad/guojiangwei/data_swx/avazu/

nohup python avazu_run.py "max_epochs=1&base_lr=0.01&batch_size=1024&gpu=0&train_file=/share/ad/guojiangwei/data_swx/avazu/train.txt&test_file=/share/ad/guojiangwei/data_swx/avazu/test.txt&feature_file=../datasets/avazu/feature.txt&model_save_path=../../offline_analysis/res/avazu_a1/" > avazu_train_0518_a1.log &

train on wangzhiqiang03 model=adin

nohup python avazu_run.py "max_epochs=1&base_lr=0.01&batch_size=1024&gpu=1&train_file=/work/paper/da_2024/data/avazu/train.txt&test_file=/work/paper/da_2024/data/avazu/test.txt&feature_file=../datasets/avazu/feature.txt&model_save_path=../../offline_analysis/res/avazu_adin/" > avazu_train_0518_adin.log &

train on wangzhiqiang03 model=a1

nohup python a1_avazu.py "max_epochs=1&base_lr=0.01&batch_size=1024&gpu=0&train_file=/work/paper/da_2024/data/avazu/train.txt&test_file=/work/paper/da_2024/data/avazu/test.txt&feature_file=../datasets/avazu/feature.txt&model_save_path=../../offline_analysis/res/avazu_a1/" > avazu_train_0518_a1.log &

train on klearn machine

/share/ad/swx/data/avazu/

## 5.19新训练：之前的都自含label

model_base

nohup python avazu_run.py "max_epochs=1&base_lr=0.01&batch_size=2048&gpu=0&train_file=/work/paper/da_2024/data/avazu/train.txt&test_file=/work/paper/da_2024/data/avazu/test.txt&feature_file=../datasets/avazu/feature.txt&model_save_path=../../offline_analysis/res/avazu_base_0519/" > avazu_train_0519_base.log &

model_a2

nohup python a2_avazu.py "max_epochs=1&base_lr=0.01&batch_size=2048&gpu=1&train_file=/work/paper/da_2024/data/avazu/train.txt&test_file=/work/paper/da_2024/data/avazu/test.txt&feature_file=../datasets/avazu/feature.txt&model_save_path=../../offline_analysis/res/avazu_a2_0519/" > avazu_train_0519_a2.log &

# 内置测试：对epoch结束的checkppoint进行测试, 会把每个batch注册的tensor都通过PrintHook打印到日志中。

# 测试结果格式:

DEBUG_DA.PrinkHook.RES[372480]=>{'model_info': {'L_da_lora': {'logits': array([[6.288787 ],[5.11567  ],[1.9173924],[4.932295 ],[0.7345135],[6.469904 ],[3.16284  ],[4.995092 ],[1.5947764],[4.1956615],[4.879301 ],[4.1956615],[4.868793 ],[3.171237 ],[4.870053 ],[4.7410417],[4.247323 ],[5.7886167],[6.469904 ],[2.8412137],[4.868793 ],[6.469904 ],[4.870053 ],[2.098771 ],[5.2960176],[4.614814 ],[5.2960176],[3.1856093],[3.041387 ],[5.8297324],[5.977958 ],[6.469904 ],[1.9173924],[1.9173924],[5.2080507],[5.977958 ],[2.098771 ],[4.247323 ],[6.288787 ],[6.288787 ],[3.041387 ],[4.870053 ],[3.0316424],[5.2080507],[0.7345135],[5.8297324],[3.183297 ],[5.8297324],[4.022764 ],[4.1213403],[3.171237 ],[4.995092 ],[2.8412137],[4.879301 ],[5.7886167],[3.171237 ],[5.8297324],[6.6003246],[4.995092 ],[5.2080507],[4.1956615],[5.11567  ],[0.7345135],[5.2080507],[5.2960176],[4.614814 ],[1.9173924],[6.288787 ],[1.5947764],[5.2960176],[6.288787 ],[3.16284  ],[4.022764 ],[5.8525314],[4.1956615],[0.7345135],[4.1956615],[4.868793 ],[2.8412137],[4.1213403],[2.9718814],[5.2080507],[5.8525314],[5.0159607],[2.8412137],[4.247323 ],[3.171237 ],[5.8297324],[4.1956615],[3.1856093],[4.879301 ],[6.288787 ],[5.2960176],[1.5947764],[2.9718814],[5.0159607],[6.6003246],[6.568682 ],[4.870053 ],[5.8297324],[4.932295 ],[3.041387 ],[4.932295 ],[4.932295 ],[4.7410417],[3.0316424],[4.879301 ],[4.614814 ],[5.0159607],[5.11567  ],[4.870053 ],[4.868793 ],[5.2080507],[5.2960176],[6.469904 ],[6.6003246],[5.11567  ],[4.247323 ],[5.0159607],[6.568682 ],[5.977958 ],[5.0159607],[2.8412137],[4.022764 ],[3.171237 ],[4.879301 ],[3.1856093],[4.247323 ]], dtype=float32), 'label': array([[0.],[1.],[1.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[1.],[0.],[0.],[0.],[1.],[0.],[0.],[0.],[0.],[1.],[1.],[0.],[0.],[1.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[1.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[1.],[0.],[0.],[0.],[0.],[1.],[0.],[0.],[0.],[0.],[0.],[0.],[1.],[0.],[0.],[0.],[0.],[0.],[1.],[1.],[0.],[1.],[1.],[0.],[0.],[0.],[0.],[0.],[1.],[0.],[0.],[0.],[0.],[1.],[1.],[0.],[1.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[0.],[1.],[1.],[0.],[0.],[0.],[0.],[0.],[0.],[1.],[0.],[1.],[1.],[0.],[1.],[0.],[0.],[0.],[0.],[1.],[0.]], dtype=float32), 'ce_loss': 3.66579, 'auc': (0.43843627, 0.43842077), 'loss_final': 712.7431}}, 'vqvae_vqvae_total_loss_L_da_lora': 709.07733, 'vqvae_vqvae_recon_loss_L_da_lora': 37.100082, 'vqvae_vqvae_ze_loss_L_da_lora': 0.07496548, 'vqvae_vqvae_qe_loss_L_da_lora': 0.07581757, 'vqvae_vqvae_xhat_loss_L_da_lora': 0.07613921, 'vqvae_vqvae_vq_loss_L_da_lora': 667.45374, 'vqvae_vqvae_ppl_loss_L_da_lora': 0.00013965202, 'loss_final': 712.7431, 'main_logits': array([[6.288787 ],[5.11567  ],[1.9173924],[4.932295 ],[0.7345135],[6.469904 ],[3.16284  ],[4.995092 ],[1.5947764],[4.1956615],[4.879301 ],[4.1956615],[4.868793 ],[3.171237 ],[4.870053 ],[4.7410417],[4.247323 ],[5.7886167],[6.469904 ],[2.8412137],[4.868793 ],[6.469904 ],[4.870053 ],[2.098771 ],[5.2960176],[4.614814 ],[5.2960176],[3.1856093],[3.041387 ],[5.8297324],[5.977958 ],[6.469904 ],[1.9173924],[1.9173924],[5.2080507],[5.977958 ],[2.098771 ],[4.247323 ],[6.288787 ],[6.288787 ],[3.041387 ],[4.870053 ],[3.0316424],[5.2080507],[0.7345135],[5.8297324],[3.183297 ],[5.8297324],[4.022764 ],[4.1213403],[3.171237 ],[4.995092 ],[2.8412137],[4.879301 ],[5.7886167],[3.171237 ],[5.8297324],[6.6003246],[4.995092 ],[5.2080507],[4.1956615],[5.11567  ],[0.7345135],[5.2080507],[5.2960176],[4.614814 ],[1.9173924],[6.288787 ],[1.5947764],[5.2960176],[6.288787 ],[3.16284  ],[4.022764 ],[5.8525314],[4.1956615],[0.7345135],[4.1956615],[4.868793 ],[2.8412137],[4.1213403],[2.9718814],[5.2080507],[5.8525314],[5.0159607],[2.8412137],[4.247323 ],[3.171237 ],[5.8297324],[4.1956615],[3.1856093],[4.879301 ],[6.288787 ],[5.2960176],[1.5947764],[2.9718814],[5.0159607],[6.6003246],[6.568682 ],[4.870053 ],[5.8297324],[4.932295 ],[3.041387 ],[4.932295 ],[4.932295 ],[4.7410417],[3.0316424],[4.879301 ],[4.614814 ],[5.0159607],[5.11567  ],[4.870053 ],[4.868793 ],[5.2080507],[5.2960176],[6.469904 ],[6.6003246],[5.11567  ],[4.247323 ],[5.0159607],[6.568682 ],[5.977958 ],[5.0159607],[2.8412137],[4.022764 ],[3.171237 ],[4.879301 ],[3.1856093],[4.247323 ]], dtype=float32), 'main_acc': (0.43843627, 0.43842077), 'epoch_num': array(3, dtype=int32)}

# 后处理

收集日志中的logits,label,group 并计算整个测试集合在每一个eopch的的wauc，auc, loss

# DEBUG:

nohup python run.py "max_epochs=10&base_lr=0.01&batch_size=128&gpu=1&train_file=/work/paper/da_2024/phoenix/outer_prerank/public_exp/datasets/user_behavior/ub_cvr_1000_1.txt&test_file/work/paper/da_2024/phoenix/outer_prerank/public_exp/datasets/user_behavior/ub_cvr_1000_1.txt&feature_file=../datasets/user_behavior/feature.txt&model_save_path=../../offline_analysis/res/ub__test/" > a.log &
