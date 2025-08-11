#!/bin/bash

dt=`date "+%Y%m%d"`

for cmd in $1;
do
echo "*****cmd:$cmd"

dthm=`date "+%Y%m%d%H%M"`

#######################################################
if [ $cmd == "dp_criteo" ]
then
     sh run_py.sh ../recall/dp_criteo.py "full_data=True&freq_th=11&src_data=train_4500w.txt&test_last_percent=0&val_split=0.02&all_path=../data/seq_data/my.dfm_all" >  logs/dp_$dt_$cmd.log
elif [ $cmd == "dp_avazu" ]
then
     sh run_py.sh ../recall/dp_avazu.py "full_data=True&freq_th=5&src_data=data.txt&test_last_percent=0&val_split=0.02&all_path=../data/avazu/" >  logs/dp_avazu_$dt_$cmd.log
elif [ $cmd == "dp_malware" ]
then
     sh run_py.sh ../recall/dp_mw.py "freq_th=5&ignore_mid=True&all_feature=True&target=finish&test_last_percent=0&val_split=0.02&all_path=../data/mw/" >  logs/dp_${dt}_${cmd}.log
else
    echo "****ERROR unknown cmd: $cmd..."
fi

wait
echo "running $cmd END   *****"

done
