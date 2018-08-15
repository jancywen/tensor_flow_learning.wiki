# 卷积神经网络 convolutional neural network

filter： 过滤器(卷积核)

padding：边缘填充 'SAME' 、 'VALID'

stride：步长


### 1.卷积层 convolution

Input：𝑛<sub>H</sub><sup>[𝑙-1]</sup> * 𝑛<sub>W</sub><sup>[𝑙-1]</sup> * 𝑛<sub>𝑐</sub><sup>[𝑙-1]</sup>

𝑓<sup>[𝑙]</sup> :filter size

𝑝<sup>[𝑙]</sup> :padding

𝑠<sup>[𝑙]</sup> :stride

𝑛<sub>𝑐</sub><sup>[𝑙]</sup> :number of filters

Each of filter: 𝑓<sup>[𝑙]</sup> * 𝑓<sup>[𝑙]</sup> * 𝑛<sub>𝑐</sub><sup>[𝑙-1]</sup>

Activation: 𝑛<sub>H</sub><sup>[𝑙]</sup> * 𝑛<sub>W</sub><sup>[𝑙]</sup> * 𝑛<sub>𝑐</sub><sup>[𝑙]</sup>

Weights：𝑓<sup>[𝑙]</sup> * 𝑓<sup>[𝑙]</sup> * 𝑛<sub>𝑐</sub><sup>[𝑙-1]</sup> * 𝑛<sub>𝑐</sub><sup>[𝑙]</sup>

bias: 𝑛<sub>𝑐</sub><sup>[𝑙]</sup> → [1, 1, 1, 𝑛<sub>𝑐</sub><sup>[𝑙]</sup>]

Output: 𝑛<sub>H</sub><sup>[𝑙]</sup> * 𝑛<sub>W</sub><sup>[𝑙]</sup> * 𝑛<sub>𝑐</sub><sup>[𝑙]</sup>

𝑛<sup>[𝑙]</sup> = (𝑛<sup>[𝑙-1]</sup> + 2 * 𝑝<sup>[𝑙]</sup> - 𝑓<sup>[𝑙]</sup>) / 𝑠<sup>[𝑙]</sup> + 1

卷积层参数个数：weights + bias


### 2.池化层 pooling

池化层总没有学习参数

1. **最大池化**： max pooling 

作用：如果在过滤器中提取到某个特征，那么保留其最大值；如果没有提取到这个特征，那么其中的最大值也很小。

常用参数：𝑓 = 2，   𝑠 = 2

计算：通道中每个通道中单独执行最大池化计算，选取每个过滤器中的最大值

最大池化层只是神经网络的一种 **静态属性**

2. **平均池化** average pooling 

选取每个过滤器中的平均值

### 3.全连接层 fully connected


## 经典网络

### 1.LeNet-5

激活函数：sigmod

conv1 → pool2 → conv3 → pool4 → fc5 → fc6

### 2.AlexNet

激活函数： Relu

AlexNet 能够处理非常相似的基本构造模块，这些模块往往包含着大量的隐藏单元或数据

### 3.AGG-16
特点：每一组卷积层进行过滤器翻倍操作

缺点：需要训练的特征数量巨大


