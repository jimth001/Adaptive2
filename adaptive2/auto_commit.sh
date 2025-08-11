#!/bin/bash

commit_message=${1:-'swx update'}
# 进入项目目录
# 提交本地改动
git status
git add -A
git commit -m "${commit_message}"

# 拉取origin master分支代码并合并
git pull --rebase origin master

# 推送本地改动到master分支
git push origin master

echo "提交、拉取、推送完成！" || exit