import numpy as np
import pandas as pd
import json



def create_dict(concept_list):

    dict_ = {}
    for i, concept_ in enumerate(concept_list):
        dict_[f"{concept_}"] = i

    with open("/home/jovyan/work/predict-follow-up-atel//data/dictionary_concept_position_vector.json", "w") as f:
        json.dump(dict_, f, indent=4)


def main():

    # df_wikify = pd.read_pickle("/home/jovyan/work/predict-follow-up-atel/data/wikify_results.pickle")
    # df_source = pd.read_csv("/home/jovyan/work/predict-follow-up-atel//data/ATEL_SOURCES_AS_CONCEPTS.csv")
    # df_source.drop("Unnamed: 0", inplace=True, axis=1)
    df_telesc = pd.read_csv("/home/jovyan/work/predict-follow-up-atel//data/ATEL_TELESCOPES_AS_CONCEPTS.csv")
    df_telesc.drop("Unnamed: 0", inplace=True, axis=1)
    # df_classe = pd.read_csv("/home/jovyan/work/predict-follow-up-atel//data/ATEL_SOURCE_CLASSES_AS_CONCEPTS.csv")
    # df_classe.drop("Unnamed: 0", inplace=True, axis=1)

    df_concepts = df_telesc # pd.concat([df_wikify, df_source, df_telesc, df_classe])

    print(df_concepts)

    pageid = np.unique(df_concepts["PageID"])
    print(len(pageid))
    create_dict(pageid)

    with open("/home/jovyan/work/predict-follow-up-atel//data/dictionary_concept_position_vector.json", "r") as f:
        dict_concept_pos = json.load(f)
    
    print(f"If odd add one: ", len(dict_concept_pos.keys()))
    scores_ = ["SearchScore", "LevenshteinScore", "GraphScore", "OntologyLocalScore", "OntologyGlobalScore", "KeywordsScore"]

    df_references = pd.read_csv("/home/jovyan/work/predict-follow-up-atel//data/ATEL_REFERENCES.csv")
    
    atels = list(set(list(df_references["ATELNO"].values) + list(df_references["Cited"].values)))
    print(len(atels))


    for atel_ in atels:
        print(atel_)
        df_tmp = df_concepts[df_concepts["ATELNO"] == atel_]
        pageids_tmp = df_tmp["PageID"].values
        # concept_score_vector = np.zeros((len(dict_concept_pos.keys()), 6))
        concept_score_vector = np.zeros((len(dict_concept_pos.keys())) + 1)

        for pageid_tmp in pageids_tmp:
            df_tmp_aux = df_tmp[df_tmp["PageID"] == pageid_tmp]
            # for j, score_ in enumerate(["SearchScore", "LevenshteinScore", "GraphScore", "OntologyLocalScore", "OntologyGlobalScore", "KeywordsScore"]):
                # concept_score_vector[dict_concept_pos[f"{pageid_tmp}"]][j] = df_tmp_aux[score_].values[0]
            concept_score_vector[dict_concept_pos[f"{pageid_tmp}"]] = df_tmp_aux["MixedScore"].values[0]

        if len(pageids_tmp) != 0:
            np.save(f"/home/jovyan/work/predict-follow-up-atel//data/data_telesc/ATEL_{atel_[-5:]}.dat", concept_score_vector)




main()