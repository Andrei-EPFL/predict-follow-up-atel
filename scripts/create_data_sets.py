import pandas as pd
import numpy as np
import torch
import os
import glob

data_path = "/home/jovyan/work/predict-follow-up-atel/"

def create_dataset():
    connection_df = pd.read_csv(f"{data_path}/data/ATEL_REFERENCES.csv")
    print(connection_df)
    first = np.unique(connection_df["Cited"].values)
    print(len(first))
    
    first_list  = []
    second_list = []
    for atel_ in first:
        if os.path.isfile(f"{data_path}/data/data_vectors/ATEL_{atel_[-5:]}.dat.npy"):
            second = connection_df[connection_df["Cited"] == atel_]["ATELNO"].values[0]
            
            if second in second_list:
                continue
            else:
                first_list.append(atel_)
                second_list.append(second)
    
    input_data  = []
    target_data = []
    for i, first_ in enumerate(first_list):
        second_ = second_list[i]
        input_data.append(np.load(f"{data_path}/data/data_vectors/ATEL_{first_[-5:]}.dat.npy")[:-1,:].T)
        target_data.append(np.load(f"{data_path}/data/data_vectors/ATEL_{second_[-5:]}.dat.npy")[:-1,:].T)        
        
    print(len(input_data), input_data[0].shape)
    print(len(target_data), target_data[0].shape)
    
    return torch.from_numpy(np.array(input_data)).float(), torch.from_numpy(np.array(target_data)).float()


def provide_labeled_concepts():
    scores_ = ["SearchScore", "LevenshteinScore", "GraphScore", "OntologyLocalScore" ,"OntologyGlobalScore", "KeywordsScore"]

    for i, file_ in enumerate(glob.glob("../data/labeled_concepts/ATEL111*")):
        df = pd.read_pickle(file_)
        if i == 0:
            df_tot = df
        else:
            df_tot = pd.concat((df_tot, df))

        print(df_tot.shape, df.shape)
        
    sample_0 = df_tot[df_tot["Human Accepted"] == "Bad"][scores_].to_numpy()
    sample_1 = df_tot[df_tot["Human Accepted"] == "Good"][scores_].to_numpy()
    print(sample_0)
    print(sample_0.shape, sample_1.shape)
    
    exit()
    train_input = torch.from_numpy(np.concatenate([sample_0[0:8], sample_1[0:8]])).float()
    train_label = torch.from_numpy(np.concatenate([np.zeros(8), np.ones(8)])).float()
    
    val_input = torch.from_numpy(np.concatenate([sample_0[8:], sample_1[8:]])).float()
    val_label = torch.from_numpy(np.concatenate([np.zeros(sample_0[8:].shape[0]), np.ones(sample_1[8:].shape[0])])).float()
    
    print(train_input.shape, train_label.shape)
    print(val_input.shape, val_label.shape)
    return train_input, train_label, val_input, val_label