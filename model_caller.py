
import numpy as np
#import tensorflow as tf 
import L0_model, L1_model, L2_model, L_inf_model

def calculate_l0(x, y):
    x, y = x.flatten(), y.flatten()
    l0 = np.sum(np.abs(x - y) > 0)
    return l0

def calculate_l1(x, y):
    x, y = x.flatten(), y.flatten()
    l1 = np.sum(np.abs(x - y))
    return l1
    pass

def calculate_l2(x, y):
    x, y = x.flatten(), y.flatten()
    l2 = np.sqrt(np.sum(np.square(x - y)))
    return l2
    pass

def calculate_linf(x, y):
    x, y = x.flatten(), y.flatten()
    linf = np.max(np.abs(x - y))
    return linf
    pass

if __name__ == "__main__":

    dim=5
    input_shape = (dim,1)

    dtype = np.float32
    rng = np.random.default_rng()
    x = (rng.random((1, dim, 1), dtype=dtype) * 4 - 2).astype(dtype)
    y = (rng.random((1, dim, 1), dtype=dtype) * 4 - 2).astype(dtype) 


    # Instantiate models
    model_l0 = L0_model.l0_model_mlp_fixed_weights(input_shape)
    model_l1 = L1_model.l1_model_mlp_fixed_weights(input_shape)
    model_l2 = L2_model.l2_model_mlp_fixed_weights(input_shape)
    model_linf = L_inf_model.linf_model_mlp_fixed_weights(input_shape)

    # Print summaries of the models
    model_l0.summary()
    model_l1.summary()
    model_l2.summary()
    model_linf.summary()

    print(f'Predicting for {x.dtype} vectors')
    l0_pred_64 = model_l0.predict([x, y])
    l0_model_value_64 = l0_pred_64.flatten()[0]  
    l1_pred_64 = model_l1.predict([x, y])
    l1_model_value_64 = l1_pred_64.flatten()[0]  
    l2_pred_64 = model_l2.predict([x, y])
    l2_model_value_64 = l2_pred_64.flatten()[0]
    linf_pred_64 = model_linf.predict([x, y])
    linf_model_value_64 = linf_pred_64.flatten()[0]
    
    print(f'Dtype = {x.dtype} \n')
    print(f"L0 Model Output: {l0_model_value_64}")
    print(f'L0 analytical output: {calculate_l0(x, y)}')

    print(f"L1 Model Output: {l1_model_value_64}")
    print(f'L1 analytical output: {calculate_l1(x, y)}')

    print(f"L2 Model Output: {l2_model_value_64}")
    print(f'L2 analytical output: {calculate_l2(x, y)}')

    print(f"Linf Model Output: {linf_model_value_64}")
    print(f'Linf analytical output: {calculate_linf(x, y)}')   
