MY_FM_PATH=$1
PART=$2

echo "MY_FM_PATH:$MY_FM_PATH"
mkdir ${MY_FM_PATH}/train_t${PART}_part
mkdir ${MY_FM_PATH}/val_t${PART}_part
mkdir ${MY_FM_PATH}/test_t${PART}_part

echo "train_path=${MY_FM_PATH}/train_t${PART}_part"

nohup split -l 100000 -d -a 3 ${MY_FM_PATH}/train_t${PART}/data.txt  ${MY_FM_PATH}/train_t${PART}_part/train.txt  &
nohup split -l 100000 -d -a 3 ${MY_FM_PATH}/val_t${PART}/data.txt ${MY_FM_PATH}/val_t${PART}_part/val.txt  &
nohup split -l 100000 -d -a 3 ${MY_FM_PATH}/test_t${PART}/data.txt ${MY_FM_PATH}/test_t${PART}_part/test.txt &
