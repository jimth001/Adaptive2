1. prepare enviroment:
   Anaconda3-5.0
   pip install numpy  -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install jieba  -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install keras  -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install redis  -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install datasketch -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install gensim -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install faiss -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install tqdm -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install deepctr==0.7.0  -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
   pip install tensorflow-gpu==1.12.3 -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
2. prepare dataset:
   transform features and split to small files with following steps

   # criteo:

   # download dataset of criteo, from https://www.kaggle.com/c/criteo-display-ad-challenge/data

   sh run_data_transform.sh "dp_criteo"
   sh run_data_split1.sh "../data/seq_data/my.dfm_fth11_-1_full"

   # download dataset of avazu:

   sh run_data_transform.sh "dp_avazu"
   sh run_data_split1.sh "../data/avazu/my.dfm_fth5_-9999_full"

   # download dataset of mwi:

   sh run_data_transform.sh "dp_malware"
   sh run_data_split2.sh "../data/mw" "t5i"
