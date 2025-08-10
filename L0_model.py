import tensorflow as tf, numpy as np
from keras.layers import Input, Lambda, Flatten, Dense, ReLU
from keras.models import Model
import keras.backend as K

def l0_model_mlp_fixed_weights(input_dim):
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

    def binary_step(x):
        return K.cast(K.greater(x, 0), K.floatx())

    # abs_dense = Dense(dim, use_bias=False, trainable=False, name="abs")
    # abs_dense_out = abs_dense(relu_out)

    abs_dense_bin = Dense(dim, use_bias=False, trainable=False, name="abs_diff_and_binary_step", activation = binary_step)
    abs_dense_bin_out = abs_dense_bin(dense1_out)

    W2 = np.zeros((2*dim, dim), dtype=np.float32)
    for i in range(dim):
        W2[i, i] = 1.0
        W2[dim+i, i] = 1.0
    abs_dense_bin.set_weights([W2])

    # def binary_step(x):
    #     return K.cast(K.greater(x, 0), K.floatx())

    #binary_out = Lambda(binary_step, name='binary_step')(abs_dense_out)

    sum_layer = Dense(1, use_bias=False, trainable=False, name='sum_of_flags', activation='relu')
    #count_out = sum_layer(binary_out)
    sum_layer_out = sum_layer(abs_dense_bin_out)

    W3 = np.ones((dim, 1), dtype=np.float32)
    sum_layer.set_weights([W3])

    output = sum_layer_out

    return Model(inputs=[x1, x2], outputs=output, name='l0_model_mlp_fixed_weights')

# model_l0 = l0_model_mlp_fixed_weights((144,1))
# model_l0.summary()