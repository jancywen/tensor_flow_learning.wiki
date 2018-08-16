# 创建视图

### 卷积层

1,初始化权重

模型中的权重在初始化时应该加入少量的噪声来打破对称性以及避免0梯度。由于我们使用的是ReLU神经元，因此比较好的做法是用一个较小的正数来初始化偏置项，以避免神经元节点输出恒为0的问题（dead neurons）。

    conv_w = tf.get_variable(shape=shape, initializer=tf.truncated_normal_initializer(stddev=0.1))
    conv_w = tf.Variable(tf.truncated_normal(shape, stddev=0.1))

2，初始化偏移量

    conv_b = tf.get_variable(shape=shape, initializer=tf.constant_initializer(0.0))

3，创建卷积层

    conv = tf.nn.conv2d(X, conv_w, strides=[1, 1, 1, 1], padding='SAME')


4，激活

    conv1_r = tf.nn.relu(tf.nn.bias_add(conv1, conv1_b))

### 池化层

    pool2 = tf.nn.max_pool(conv1_r, ksize=[1, 2, 2, 1], strides=[1, 2, 2, 1], padding='SAME')

最大池化层是神经网络的静态属性，无需学习

### 全连接层
将数据拉开，保留第一纬度（训练样本的数量）

    pool2_shape = pool2.get_shape().as_list()
    nodes = pool2_shape[1] * pool2_shape[2] * pool2_shape[3]
    reshaped = tf.reshape(pool2, [pool2_shape[0], nodes])

    fc1_weights = tf.get_variable('weight', [nodes, FC_SIZE], initializer=tf.truncated_normal_initializer(stddev=0.1))
    fc1_biases = tf.get_variable('bias', [FC_SIZE], initializer=tf.constant_initializer(0.0))
    fc1 = tf.nn.relu(tf.matmul(reshaped, fc1_weights) + fc1_biases)

**dropout**

`dropout` 是指在深度学习网络的训练过程中，按照一定的概率将一部分神经网络单元暂时从网络中丢弃，相当于从原始的网络中找到一个更瘦的网络

`dropout` 是 `CNN` 中防止过拟合提高泛化性能的一大利器。用在全连接层。

    if train:
        fc1 = tf.nn.dropout(fc1, 0.5)

### 输出层
可以输出概率

    logits = fc1
    y_prob = tf.nn.softmax(logits=logits, name='y_prob')

另外，卷积层和全连接层还可以用 `tf.layers` 中的方法创建

    tf.layers.conv2d()
    tf.layers.dense()

可以用下列方法获取所有的张量（ `tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)` 所有在图创建过程中的变量） 

    def get_model_params():
        gvars = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES) 
        return {gvar.op.name: value for gvar, value in zip(gvars, tf.get_default_session().run(gvars))}

# 训练和评估模型

### 损失函数
`cnn` 分类问题采用交叉熵作为损失函数

    cross_entropy = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_, logits=logits)

为方便计算可以取其平均值

    loss = tf.reduce_mean(cross_entropy)

### 训练
引入 `adam` 进行梯度下降训练

    optimizer = tf.train.AdamOptimizer()
    training_op = optimizer.minimize(loss)

### 精度

    correct = tf.nn.in_top_k(logits, y, 1)
    accuracy = tf.reduce_mean(tf.cast(correct, tf.float32))