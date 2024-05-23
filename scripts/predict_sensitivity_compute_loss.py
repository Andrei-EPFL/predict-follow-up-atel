import numpy as np
import pandas as pd
import os
import glob
import sklearn.metrics as skm



main_model_path = "/home/jovyan/work/predict-follow-up-atel/data/probabilistic_models/"
model_files = glob.glob(f"{main_model_path}/*.npy")
print(len(model_files))

list_good = np.array([1, 2, 4, 8, 16, 32, 64, 128])
# list_good = np.array(list(set([1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 17, 18, 20, 24, 32, 33, 34, 36, 40, 48, 64, 65, 66, 68, 72, 80, 96, 128, 129, 130, 132, 136, 144])))

# list_good = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 75, 88, 107, 128, 131, 136, 139, 143, 154, 155])

case_ = "None"
max_conf_mat = 1e6
min_conf_mat = 0
case_1 = "None"
for ind_ in range(1, 2, 1):
    lim_ = ind_ / 10.
    for norm_ in ["max", "sum"]:
        for first_type in ["single"]:
            for second_type in ["single"]:
                model_file = f"{main_model_path}/train_first_{first_type}_second_{second_type}.dat.npy"
                if os.path.isfile(model_file):
                    model_filename = os.path.basename(model_file)

                    pred_0 = np.load(f"{main_model_path}/predictions/{model_filename}_norm_{norm_}_prediction.npy")                    
                    true_0 = np.load(f"{main_model_path}/predictions/{model_filename}_norm_{norm_}_true.npy")

                    true_ = true_0[:, list_good]
                    pred_ = pred_0[:, list_good]

                    arg_pred_ = np.argsort(pred_, axis=1)
                    np.put_along_axis(pred_, arg_pred_[:, :-3], 0, axis=1)
                    np.put_along_axis(pred_, arg_pred_[:, -3:], 1, axis=1)
                    # pred_[pred_!=0] = 1
                    
                    # pred_[pred_<lim_] = 0
                    # pred_[pred_>=lim_] = 1

                    conf_mat = skm.confusion_matrix(true_.flatten(), pred_.flatten()) / (true_0.shape[0])
                    x_c_m = conf_mat[1,0] + conf_mat[0,1]
                    text_ = "{:<70}".format(f"{model_filename}_norm_{norm_}") + f"lim={str(lim_)}; x_c_m={x_c_m}, {conf_mat.flatten()}"
                    
                    if x_c_m < max_conf_mat:
                        case_ = text_
                        max_conf_mat = x_c_m
                        
                    if conf_mat[1,1] > min_conf_mat:
                        min_conf_mat = conf_mat[1,1]
                        case_1 = text_
                    print(text_, "%.4f, %.4f" % (skm.mean_squared_error(true_, pred_, multioutput='raw_values').sum(), skm.mean_absolute_error(true_, pred_, multioutput='raw_values').sum()))

                    
print(f"END! The best case is {case_}, with x_c_m= {max_conf_mat}") 
print(f"END! The best case is {case_1}, with 1 being 1 = {min_conf_mat}") 
