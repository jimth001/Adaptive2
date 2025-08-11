MY_FM_PATH=$1

echo "MY_FM_PATH:$MY_FM_PATH"
mkdir ${MY_FM_PATH}_train_part
mkdir ${MY_FM_PATH}_val_part
mkdir ${MY_FM_PATH}_test_rand_part

nohup split -l 100000 -d -a 3 ${MY_FM_PATH}_train/data.txt  ${MY_FM_PATH}_train_part/train.txt  &
nohup split -l 100000 -d -a 3 ${MY_FM_PATH}_val/data.txt ${MY_FM_PATH}_val_part/val.txt  &
nohup split -l 100000 -d -a 3 ${MY_FM_PATH}_test_rand/data.txt ${MY_FM_PATH}_test_rand_part/test.txt &


