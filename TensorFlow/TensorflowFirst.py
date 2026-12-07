import tensorflow as tf

# print(tf.__version__)

# a = tf.constant(30)
# b = tf.constant(50)
# c = a + b
# print(c)
# print(c.numpy())



# a = tf.constant([1, 2, 3])
# b = tf.constant([4, 5, 6])
# c = a + b
# print(c)
# print(c.numpy())



# @tf.function
# def add(x, y):
#     return x + y
# result = add(10, 20)
# print(result)
# print(result.numpy())



# @tf.function
# def add_array(a, b):
#     return a + b
# x = tf.constant([1, 2, 3])
# y = tf.constant([4, 5, 6])
# result = add_array(x, y)
# print(result)
# print(result.numpy())



# a = tf.Variable([1, 2, 3])
# b = tf.Variable([4, 5, 6])
# c = a + b
# print(c)
# print(c.numpy())



# x = tf.Variable(100)
# print("Before : ", x.numpy())
# x.assign(200)
# print("After : ", x.numpy())