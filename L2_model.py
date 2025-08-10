import tensorflow as tf, numpy as np
from keras.layers import Input, Lambda, Flatten, Dense, ReLU
from keras.models import Model
import keras.backend as K

def l2_model_mlp_fixed_weights(input_dim):
    x1 = Input(shape=input_dim, name='vector1')
    x2 = Input(shape=input_dim, name='vector2')
    f1 = Flatten()(x1)
    f2 = Flatten()(x2)

    dim = input_dim[0]
    concat = tf.keras.layers.Concatenate()([f1, f2])#stack

    #first dense layers
    #obtain x_i - y_i and y_i - x_i
    dense1_layer = Dense(2*dim, use_bias=False, name='diffs', activation='relu')
    dense1_out = dense1_layer(concat)
    #manually set weights
    W1 = np.zeros((2*dim,2*dim), dtype=np.float32)
    for i in range(dim):
        W1[i, i] = 1.0 #x_i
        W1[i, dim+i] = -1.0 #-y_i
        W1[dim+i, i] = -1.0 #-x_i
        W1[dim+i, dim+i] = 1 #y_i
    dense1_layer.set_weights([W1])
    #apply relu
    #relu_out = ReLU()(dense1_out)

    # abs_dense = Dense(dim, use_bias=False, trainable=False, name="abs")
    # abs_dense_out = abs_dense(relu_out)
    abs_dense_sq = Dense(dim, use_bias=False, trainable=False, name="abs_and_square", activation=lambda x: K.square(x))
    abs_dense_sq_out = abs_dense_sq(dense1_out)

    W2 = np.zeros((2*dim, dim), dtype=np.float32)
    for i in range(dim):
        W2[i, i] = 1.0
        W2[dim+i, i] = 1.0
    #bs_dense.set_weights([W2])
    abs_dense_sq.set_weights([W2])

    #square_out = Lambda(lambda x: K.square(x), name='square')(abs_dense_out)

    sum_layer = Dense(1, use_bias=False, trainable=False, name='sum_squares', activation=lambda x: K.sqrt(x))
    #sum_out = sum_layer(square_out)
    sum_out = sum_layer(abs_dense_sq_out)

    W3 = np.ones((dim, 1), dtype=np.float32)
    sum_layer.set_weights([W3])

    #l2_out = Lambda(lambda x: K.sqrt(x), name='l2_distance')(sum_out)
    l2_out = sum_out

    return Model(inputs=[x1, x2], outputs=l2_out, name='l2_model_mlp_fixed_weights')

# model_l2 = l2_model_mlp_fixed_weights((144,1))
# model_l2.summary()

# import tensorflow as tf
# from keras.layers import Layer

# class Square(Layer):
#     def call(self, inputs):
#         return tf.square(inputs)

# class Sqrt(Layer):
#     def call(self, inputs):
#         return tf.sqrt(inputs)

# # then in your model
# square_out = Square(name="square")(abs_out)
# sum_out    = Dense(1, …)(square_out)
# l2_out     = Sqrt(name="l2_distance")(sum_out)
