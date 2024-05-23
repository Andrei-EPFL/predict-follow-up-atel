import numpy as np
import pandas as pd
import os
import glob
import sklearn.metrics as skm

from aux_functions import find_sensitivity


def prepare_sensitivity_vector(model, sensitivity, type_=None):    
    sens_vec = np.zeros(model.shape[0])
    
    if type_ == "all":
        sens_vec[sensitivity] = 1
    
    elif type_ == "single":
        _, list_b, _ = find_sensitivity(sensitivity)
        for bit_ in list_b:
            sens_vec[bit_] = 1

    elif type_ == "pairoftwo":
        _, _, list_b_12 = find_sensitivity(sensitivity)
        for bit_ in list_b_12:
            sens_vec[bit_] = 1
    else:
        print(f"You chose {type_}. This does not exist!")
        os._exit()
    
    sens_vec[0] = 0
    return sens_vec

def compute_loss_for_model(model_file, first_sens, second_sens, first_type_="pairoftwo", second_type_="single", norm_="max"):
    model = np.load(model_file)
    pred_sens_vec = np.zeros(model.shape[0])

    first_sens_vec  = prepare_sensitivity_vector(model, first_sens, type_=first_type_)
    second_sens_vec = prepare_sensitivity_vector(model, second_sens, type_=second_type_)

    bits_sens_vec = np.argwhere(first_sens_vec)
    
    if bits_sens_vec.shape[0] == 1:
        bits_sens_vec = [bits_sens_vec.squeeze()]
    else:
        bits_sens_vec = bits_sens_vec.squeeze()
    
    for bit_ in bits_sens_vec:
        y__ = model[bit_, :]
        y__[0] = 0
        
        if norm_ == "max":
            norm_fac = np.max(y__)
        elif norm_ == "sum":
            norm_fac = np.sum(y__)
        else:
            print("wrong norm fac")
            norm_fac = 1
        
        if norm_fac == 0:
            norm_fac = 1

        pred_sens_vec += (y__ / norm_fac)

    if norm_ == "max":
        norm_fac = np.max(pred_sens_vec)
    elif norm_ == "sum":
        norm_fac = np.sum(pred_sens_vec)
    else:
        print("wrong norm fac")
        norm_fac = 1
        
    if norm_fac == 0:
        norm_fac = 1
    
    normalized_pred_sens_vec = pred_sens_vec / norm_fac

    return normalized_pred_sens_vec, second_sens_vec
    
df_ref_sens = pd.read_csv("/home/jovyan/work/predict-follow-up-atel/data/probabilistic_models/ATEL_REF_SEN_no_tel_repetition_TEST.csv")

df_compute = df_ref_sens

main_model_path = "/home/jovyan/work/predict-follow-up-atel/data/probabilistic_models/"
model_files = glob.glob(f"{main_model_path}/train_*.npy")
print(len(model_files))

for norm_ in ["max", "sum"]:
    for first_type in ["pairoftwo"]:
        for second_type in ["pairoftwo"]:
            model_file = f"{main_model_path}/train_first_{first_type}_second_{second_type}.dat.npy"
            if os.path.isfile(model_file):
                model_filename = os.path.basename(model_file)

                counter = 0

                pred_ = []
                true_ = []

                for i, (atel_f, sen_f, atel_s, sen_s) in enumerate(zip(df_ref_sens["Cited"], df_ref_sens["Cited_sens"], df_ref_sens["ATELNO"], df_ref_sens["ATELNO_sens"])):

                    first_sens  = sen_f
                    second_sens = sen_s
                    if first_sens == 0 or second_sens == 0:
                        counter += 1
                    else:
                        normalized_pred_sens_vec, second_sens_vec = compute_loss_for_model(model_file, first_sens, second_sens, first_type_=first_type, second_type_=second_type, norm_=norm_)
                        pred_.append(normalized_pred_sens_vec)
                        true_.append(second_sens_vec)

                    if i%1000 == 0:
                        print(i)


                np.save(f"{main_model_path}/predictions/{model_filename}_norm_{norm_}_prediction", np.array(pred_))
                np.save(f"{main_model_path}/predictions/{model_filename}_norm_{norm_}_true", np.array(true_))


# print(counter)
# size_ = len(df_compute["Cited"]) - counter

# print("LSE", m_1_lse_t / size_, m_2_lse_t / size_, m_3_lse_t / size_, m_4_lse_t / size_, m_5_lse_t / size_)
# print("LAE", m_1_lae_t / size_, m_2_lae_t / size_, m_3_lae_t / size_, m_4_lae_t / size_, m_5_lae_t / size_)
# print("CRE", m_1_cre_t / size_, m_2_cre_t / size_, m_3_cre_t / size_, m_4_cre_t / size_, m_5_cre_t / size_)

# print("Reference simple 0 prediction:")
# print("LSE 0.8933649289099526 1.7367035281727226 1.7367035281727226 1.7367035281727226 1.7367035281727226")
# print("LAE 0.8933649289099526 1.7367035281727226 1.7367035281727226 1.7367035281727226 1.7367035281727226")
# print("CRE 4.511364252921647  8.770102744554444  8.770102744554444  8.770102744554444  8.770102744554444")
