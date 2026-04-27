# 指纹训练请访问
- wknn rf 新方法新增地址：/api/wifidata/fingerprinting/
- cnn 新增地址：/api/wifidata/cnnpredict/
- 新增deep learning目录 cnn dataset model train


# 报错 注意安装
```
conda install lightning -c conda-forge
pip install --upgrade threadpoolctl
pip install -U 'tensorboardX'
pip install -U 'tensorboard'

# 图神经网络
pip install torch torch-geometric
```

# 运行

python3 manage.py runserver [IP][端口]
python manage.py runserver 0.0.0.0:8000 让服务器监听所有API的请求，8000为默认端口，可更换其他端口

# 建议

- 初次运行时请使用python虚拟环境来配置环境,使用[pip install -r requirements.txt]安装必要的库
- 务必在虚拟环境下运行程序
- 为了让cnn等深度学习模型准确更高，建议分别在每个位置采集训练集，测试集，验证集。
-    GNN训练，如果数据中的wifi bssid多出来了，就要重新训练模型
- 所有API路径都在 api/urls 文件里

# 训练损失查看
```
pip install  tensorboard
启动 查看
tensorboard --logdir=logs 
```

