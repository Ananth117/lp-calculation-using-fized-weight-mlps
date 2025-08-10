import tensorflow as tf, numpy as np
from keras.layers import Input, Lambda, Flatten, Dense, ReLU
from keras.models import Model
import keras.backend as K

def l1_model_mlp_fixed_weights(input_dim):
    x1 = Input(shape=input_dim, name='vector1')
    x2 = Input(shape=input_dim, name='vector2')
    #flattening (144,1) to (144,)
    f1 = Flatten()(x1)
    f2 = Flatten()(x2)

    dim = input_dim[0]
    concat = tf.keras.layers.Concatenate()([f1, f2])#stack

    #first dense layers
    #obtaisn x_i - y_i and y_i - x_i
    dense1_layer = Dense(2*dim, use_bias=False, name='diffs', activation='relu')
    dense1_out = dense1_layer(concat)
    #manually set weights
    W1 = np.zeros((2*dim,2*dim), dtype=np.int8)
    for i in range(dim):
        W1[i, i] = 1 #x_i
        W1[i, dim+i] = -1 #-y_i
        W1[dim+i, i] = -1 #-x_i
        W1[dim+i, dim+i] = 1 #y_i
    dense1_layer.set_weights([W1])
    #apply relu
    #relu_out = ReLU()(dense1_out)

    #second dense layer with all weights = 1 for summation
    dense2_layer = Dense(1, use_bias=False, name='sum', activation='relu')
    dense2_out = dense2_layer(dense1_out)

    dense2_layer.set_weights([np.ones((2*dim, 1), dtype=np.int8)])
    
    out = dense2_out

    return Model(inputs=[x1, x2], outputs = out)
    pass
