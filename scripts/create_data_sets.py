import pandas as pd
import numpy as np
import torch
import os
import glob

data_path = "/home/jovyan/work/predict-follow-up-atel/"

def save_dataset(input_f, target_f):
    connection_df = pd.read_csv(f"{data_path}/data/ATEL_REFERENCES.csv")
    print(connection_df)
    first = np.unique(connection_df["Cited"].values)
    print(len(first))
    
    first_list  = []
    second_list = []
    for atel_ in first:
        if os.path.isfile(f"{data_path}/data/data_telesc/ATEL_{atel_[-5:]}.dat.npy"):
            second = connection_df[connection_df["Cited"] == atel_]["ATELNO"].values[0]
            if os.path.isfile(f"{data_path}/data/data_telesc/ATEL_{second[-5:]}.dat.npy"):
            
                if second in second_list:
                    continue
                else:
                    first_list.append(atel_)
                    second_list.append(second)
    
    input_data  = {}
    target_data = {}
    for i, first_ in enumerate(first_list):
        second_ = second_list[i]
        input_data[first_ + " " + str(i)]   = np.load(f"{data_path}/data/data_telesc/ATEL_{first_[-5:]}.dat.npy").T
        target_data[second_ + " " + str(i)] = np.load(f"{data_path}/data/data_telesc/ATEL_{second_[-5:]}.dat.npy").T

    df_i = pd.DataFrame(input_data)
    df_i.to_csv(input_f, index=False)
    
    df_t = pd.DataFrame(target_data)
    df_t.to_csv(target_f, index=False)
    print(df_i.shape, df_t.shape, len(first_list), len(second_list))
    return df_i, df_t


def create_dataset():
    input_f  = f"{data_path}/data/input_data_telesc_1.csv"
    target_f = f"{data_path}/data/target_data_telesc_1.csv"
    
    if os.path.isfile(input_f) and os.path.isfile(target_f):
        print("the files exist")
        df_i = pd.read_csv(input_f)
        df_t = pd.read_csv(target_f)

    else:
        df_i, df_t = save_dataset(input_f, target_f)

    return torch.from_numpy(df_i.to_numpy().T).unsqueeze(1).float(), torch.from_numpy(df_t.to_numpy().T).unsqueeze(1).float()
    
    
def provide_labeled_concepts():
    scores_ = ["SearchScore", "LevenshteinScore", "GraphScore", "OntologyLocalScore" ,"OntologyGlobalScore", "KeywordsScore"]

    for i, file_ in enumerate(glob.glob("../data/labeled_concepts/ATEL111*")):
        df = pd.read_pickle(file_)
        df.drop("Unnamed: 0", axis=1, inplace=True)
        if i == 0:
            df_tot = df
        else:
            df_tot = pd.concat((df_tot, df))

        
    sample_0 = df_tot[df_tot["Human Accepted"] == "Bad"][scores_].to_numpy()
    sample_1 = df_tot[df_tot["Human Accepted"] == "Good"][scores_].to_numpy()
    # print(sample_1, df_tot[df_tot["Human Accepted"] == "Good"].iloc[[2]])
    print(sample_0.shape, sample_1.shape)
    
    l_t_0 = int(sample_0.shape[0] / 2)
    l_t_1 = int(sample_1.shape[0] / 2)
    
    l_v_0 = sample_0.shape[0] - l_t_0
    l_v_1 = sample_1.shape[0] - l_t_1
    
    print(l_t_0, l_t_1, l_v_0, l_v_1)

    train_input = torch.from_numpy(np.concatenate([sample_0[0: l_t_0], sample_1[0: l_t_1]])).float()
    train_label = torch.from_numpy(np.concatenate([np.zeros(l_t_0),    np.ones(l_t_1)    ])).float()
    
    train_shuffle = torch.randperm(train_label.shape[0])
    train_label = train_label[train_shuffle]
    train_input = train_input[train_shuffle, :]
    
    val_input = torch.from_numpy(np.concatenate([sample_0[l_t_0: ], sample_1[l_t_1:]])).float()
    val_label = torch.from_numpy(np.concatenate([np.zeros(l_v_0),   np.ones(l_v_1)  ])).float()
    
    print("Train sample:", train_input.shape, train_label.shape)
    print("Validation sample:", val_input.shape, val_label.shape)
    
    return train_input, train_label, val_input, val_label, l_t_1, l_t_0