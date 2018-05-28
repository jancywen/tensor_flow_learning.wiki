# 001 概述
## TensorFlow安装
采用conda工具安装
1. 创建一个新的环境 tensor_flow
`conda create --name tensor_flow`
2. 安装依赖库
`conda install python`
`conda install tensorflow`

## TensorFlow使用基础
1. TensorFlow 使用图（graphs）来表示计算
2. 在会话（Session）中执行图
3. 使用张量（tensors）来代表数据
4. 通过变量（Variables）维持状态
5. 使用供给（feeds）和取回（fetches）将数据传入或传出任何操作

## TensorFlow计算过程
TensorFlow是一个以图（graphs）来表示计算的编程系统，图中的节点称之为op（operation的缩写）。一个op获得零或多个张量（tensors）执行计算，产生零个或多个张量。张量是一个按类型划分的多维数组。
TensorFlow的图是一种对计算的抽象描述。在计算开始前，图必须在会话（Session()）中被启动。会话将图中的op分发到如CPU或GPU之类的设备（Devices()）上，同时提供执行op的方法。这些方法执行后，将产生的张量（tensor）返回。在python中将返回numpy的ndarray对象。