import pandas as pd
import numpy as np
import torch
import os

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
