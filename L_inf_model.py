import tensorflow as tf
import numpy as np
from keras.layers import Input, Flatten, Dense, ReLU, Lambda, Reshape, Concatenate, TimeDistributed
from keras.models import Model
import keras.backend as K


def multiplication_network():
    x_in = Input((1,), name='x')
    y_in = Input((1,), name='y')
    input = Concatenate()([x_in, y_in])

    sum_diff_sq_layer = Dense(2, use_bias=False, trainable=False, name='sum_and_diff', activation=lambda x: K.square(x))
    sum_layer_out = sum_diff_sq_layer(input)

    W2 = np.zeros((2, 2), dtype=np.float32)
    W2[0, 0] = 1.0  # x
    W2[0, 1] = 1.0  # y
    W2[1, 0] = 1.0  # x
    W2[1, 1] = -1.0  # -y
    sum_diff_sq_layer.set_weights([W2])

    sum_layer = Dense(1, use_bias=False, trainable=False, name='sum', activation=None)
    sum_out = sum_layer(sum_layer_out)

    W_sum = np.zeros((2, 1), dtype=np.float32)
    W_sum[0, 0] = 1.0
    W_sum[1, 0] = -1.0
    sum_layer.set_weights([W_sum])

    final_layer = Dense(1, use_bias= False, trainable=False, name='final_output', activation=None)
    final_out = final_layer(sum_out)

    W_final = 0.25 * np.ones((1, 1), dtype=np.float32)  # 0.25 for multiplication
    final_layer.set_weights([W_final])

    output = final_out

    return Model(inputs=[x_in, y_in], outputs=output, name='multiplication_network')


def multiplication_activation_fn(x, y):
    sum_squared = (x+y) **2
    diff_squared = (x-y) **2
    sum = sum_squared - diff_squared
    final = 0.25 * sum
    return final



def linf_model_mlp_fixed_weights(input_dim):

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
    
    def binary_step_winner_sel(x):
        return K.cast(K.greater_equal(x, 0), K.floatx())
 
    abs_layer = Dense(dim, use_bias=False, trainable=False, name="abs", activation=None)
    a = abs_layer(dense1_out)#for the multiplication neuron
    W2 = np.zeros((2*dim, dim), dtype=np.float32)
    for i in range(dim):
        W2[i,i] = 1.0
        W2[dim + i, i] = 1.0
    abs_layer.set_weights([W2])

    
    M = dim*(dim-1)
    comp_layer = Dense(M, use_bias=False, trainable=False, name="pairs", activation=binary_step)
    comp_layer_out = comp_layer(a)
    W3 = np.zeros((dim, M), dtype=np.float32)

    k = 0
    for i in range(dim):
        for j in range(dim):
            if i==j: 
                continue
            W3[i, k] =  1.0   # a_i
            W3[j, k] = -1.0   # -a_j
            k += 1
    comp_layer.set_weights([W3])

    # b = Lambda(lambda x: K.cast(K.greater_equal(x, 0.0), K.floatx()),
    #            name="cmp_step")(comp_layer_out)

    
    win_layer = Dense(dim, use_bias=True, trainable=False, activation=binary_step_winner_sel, name="winner_selector")
    w4 = np.zeros((M, dim), dtype=np.float32)
    k = 0
    for i in range(dim):
        for j in range(dim):
            if i==j: continue
            w4[k, i] = 1.0
            k += 1
    bias = np.full((dim,), -(dim-1), dtype=np.float32)  # bias = -(dim-1)
    c = win_layer(comp_layer_out)
    win_layer.set_weights([w4, bias])

    print(f'c.shape = {c.shape}')


    # sel = Lambda(lambda x: x[0]*x[1],
    #              name="select")([c, a])  # shape=(dim,)

    multiply_net = multiplication_network()

    c_exp = Reshape((dim, 1), name='c_expanded')(c)#ahape=(dim, 1)
    a_exp = Reshape((dim, 1), name='a_expanded')(a)

    mul_net = TimeDistributed(multiply_net, name='multiplication_network')
    sel = mul_net([c_exp, a_exp])  # shape=(dim, 1)
    print(f'sel shape = {sel.shape}')
    sel2 = Flatten()(sel)  # shape=(dim,)
    #sel = Lambda(lambda x: K.squeeze(x, -1))(mul_net)



    
    out_layer = Dense(1, use_bias=False, trainable=False, name="Linf", activation='relu')
    out = out_layer(sel2)
    W_out = np.ones((dim,1), dtype=np.float32)
    out_layer.set_weights([W_out])

    return Model(inputs=[x1,x2], outputs=out, name="Linf_fixed_mlp")
    # debug_model = Model(inputs=[x1, x2], outputs=[a, c, sel2, out], name="linf_debug")
    # return debug_model

# Example instantiation:
# model_linf = linf_model_mlp_fixed_weights((144,1))
# model_linf.summary()
# multi_moedl = multiplication_network()
# m_pred = multi_moedl.predict([np.array([[34.0]]), np.array([[2.0]])])
# print(m_pred)
# print(m_pred.flatten()[0])

# def calculate_linf(x, y):
#     x, y = x.flatten(), y.flatten()
#     linf = np.max(np.abs(x - y))
#     return linf

# y = np.array([[[0.0],[2.5],[1.0]]])
# x = np.array([[[0.0],[1.0],[3.0]]])

# dim= x.shape[1]
# input_shape = (dim,1)

# debug_model = linf_model_mlp_fixed_weights(input_shape)
# debug_model.summary()

# a_val, c_val, sel_val, out_val = debug_model.predict([x, y])
# print("a (absolute diffs)          :", a_val)
# print("c (winner selector one-hot) :", c_val)
# print("sel (a * c)                 :", sel_val)
# print("final Linf output           :", out_val)
# print("analytical Linf             :", calculate_linf(x, y))