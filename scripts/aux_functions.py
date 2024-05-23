import pandas as pd
import numpy as np
import os


def bits(ask="try"):
    if ask == "None":               return 0   #(0 0 0 0 0 0 0 0)
    if ask == "gamma-ray":          return 1   #(0 0 0 0 0 0 0 1)
    if ask == "x-ray":              return 2   #(0 0 0 0 0 0 1 0)
    if ask == "ultraviolet":        return 4   #(0 0 0 0 0 1 0 0)
    if ask == "optical":            return 8   #(0 0 0 0 1 0 0 0)
    if ask == "infrared":           return 16  #(0 0 0 1 0 0 0 0)
    if ask == "radio":              return 32  #(0 0 1 0 0 0 0 0)
    if ask == "cosmic-ray":         return 64  #(0 1 0 0 0 0 0 0)
    if ask == "gravitational-wave": return 128 #(1 0 0 0 0 0 0 0)
    print(f"You have asked for {ask}. Which does not exist. Please check bits() function.")
    os._exit(1)
    
def compute_sensitivity(colors):
    final_ = 0
    for color in colors:
        final_ = np.bitwise_or(bits(ask=color), final_)
        
    return final_

def find_sensitivity(bit_integer):
    list_o    = []
    list_b    = []
    list_b_12 = []
    
    colors = ['gravitational-wave', 'radio', 'ultraviolet', 'optical', 'gamma-ray', 'infrared', 'x-ray', 'cosmic-ray']

    for sens in colors:
        bit_ = bits(ask=sens)
        if np.bitwise_and(bit_, bit_integer) == bit_:
            list_o.append(sens)
            list_b.append(bit_)

    for i_1 in range(len(colors)):
        s_1 = colors[i_1]
        b_1 = bits(ask=s_1)
        for i_2 in range(i_1, len(colors), 1):
            s_2 = colors[i_2]
            b_2 = bits(ask=s_2)

            if i_1 != i_2:
                b_12 = np.bitwise_or(b_1, b_2)

                if np.bitwise_and(b_12, bit_integer) == b_12:
                    list_b_12.append(b_12)
            else:
                if b_2 == bit_integer:
                    list_b_12.append(b_2)
                
    
    return list_o, list_b, list_b_12