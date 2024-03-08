import pandas
import numpy as np
import torch


data_path = "/home/jovyan/work/predict-follow-up-atel/"

def create_dataset():
    connection_df = pd.read_csv(f"{data_path}/data/ATEL_REFERENCES.csv")
    print(connection_df)