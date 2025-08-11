import os
import datetime
import logging

LOG_DIR = '/home/lixao/data3/swx/logs'

def print_log(log_str, log_file=None):
    print(log_str)
    with open(os.path.join(log_file, 'log.txt'), 'a') as f:
        f.write(f'[{datetime.datetime.now().strftime("%H:%M:%S")}] {log_str}\n')
