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

### 4.激活函数
激活函数的引入为的是增加整个网络的表达能力(即非线性)。否则，若干线性操作层的堆叠仍然只能起到线性映射的作用，无法形成复杂的函数。

1. **sigmoid**

`Sigmoid` 型函数也称 `Logistic` 函数:

![sigmoid01](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/cnn/cnn_sigmoid_1.jpg)

经过 `sigmoid` 型函数作用后，输出响应的值域被压缩到 [0, 1] 之间，而 0 对应了生物神经元的“抑制状态”，1 则恰好对应了“兴奋状态”。不过再深入的观察还能发现在 `sigmoid` 函数两端，对于大于 5 (或小于 −5)的值无论多大(或多小)都会压缩到 1 (或 0 )。如此便带来一个严重问题，即梯度的“**饱和效应**”( `saturation effect` )。对照 `sigmoid` 型函数的梯度图，大于 5 (或小于 −5)部分的梯度接近 0 ，这会导致在误差反向传播过程中导数处于该区域的误差将很难甚至根本无法传递至前层， 进而导致整个网络无法训练。此外，在参数初始化的时候还需特别注意，要避免初始化参数直接将输出值域带入这一区域: 一种可能的情形是当初始化参数过大时，将直接引发梯度饱和效应而无法训练。

![sigmoid02](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/cnn/cnn_sigmoid_2.jpg)

2. **relu**

![relu01](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/cnn/cnn_relu_1.jpg)

relu函数消除了 sigmoid函数的梯度饱和效应，实验表明，relu函数有助于随机梯度下降方法收敛

![relu02](https://github.com/jancywen/roo/blob/master/ml_algorithm_image/cnn/cnn_relu_2.jpg)

### 目标函数

目标函数的作用则用来衡量该预测值与真实样本标记之间的误差。在当下的卷积神经网络中，**交叉熵损失函数**和 **𝓁<sub>2</sub>损失函数**分别是分类问题和回归问题中最为常用的目标函数。

## 经典网络

### 1.LeNet-5

激活函数：sigmod

conv1 → pool2 → conv3 → pool4 → fc5 → fc6

### 2.AlexNet

激活函数： Relu

AlexNet 能够处理非常相似的基本构造模块，这些模块往往包含着大量的隐藏单元或数据


贡献：`AlexNet` 在整个卷积神经网络甚至连接主义机器学习发展过程中占据里程碑的地位

1. 首次将卷积神经网络应用于计算机视觉领域的海量图像数据集 `ImageNet`（该数据集共计 1000 类图像，图像总数约 128 多万张），揭示了卷积神经网络拥有强大的学习能力和表示能力。另一方面，海量数据同时也使卷积神经网络免于过拟合。可以说二者相辅相成，缺一不可。自此便引发了深度学习，特别是卷积神经网络在计算机视觉中“井喷”式的研究。

2. 利用 `GPU` 实现网络训练。

3. 一些训练技巧的引入使“不可为”变“可为”,甚至是“大有可为”。如 relu 激活函数、局部响应规范化操作、为防止过拟合而采取的数据增广( `data augmentation` )和随机失活( `dropout` )等，这些训练技巧不仅保证了模型性能，更重要的是为后续深度卷积神经网络的构建提供了范本。实际上，此后的卷积神经网络大体都是遵循这一网络构建的基本思路。

### 3.AGG-16
特点：每一组卷积层进行过滤器翻倍操作

缺点：需要训练的特征数量巨大


