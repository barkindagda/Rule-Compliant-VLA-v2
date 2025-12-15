import os

# ==========================================================
# [CUSTOM] VLA Dataset Registration
# ==========================================================
# This points to the file you generated in the root directory.
# If you moved it, update the path below.
VLA_JSON_PATH = os.path.abspath("qwen_vla_dataset.json")

QWEN_VLA_DATASET = {
    "annotation_path": VLA_JSON_PATH,
    "data_path": "", # Leave empty because your JSON already contains absolute image paths
}

# ==========================================================
# Standard Datasets (Placeholders/Examples from original repo)
# ==========================================================
CAMBRIAN_737K = {
    "annotation_path": "playground/data/cambrian/jsons/cambrian737k.jsonl",
    "data_path": "playground/data/cambrian/data",
}

# ==========================================================
# The Main Registry Dictionary
# ==========================================================
data_dict = {
    # Your Custom Dataset
    "qwen_vla_dataset": QWEN_VLA_DATASET,
    
    # Standard Examples
    "cambrian_737k": CAMBRIAN_737K,
}


def data_list(dataset_names):
    """
    Parses the dataset string (e.g., "qwen_vla_dataset%100") 
    and returns the configuration.
    """
    datasets = []
    for name in dataset_names:
        sampling_rate = 1.0
        if "%" in name:
            name, sampling_rate = name.split("%")
            sampling_rate = float(sampling_rate) / 100
            
        if name not in data_dict:
            raise ValueError(f"Dataset {name} not found in data_dict! Available: {list(data_dict.keys())}")
            
        dataset_config = data_dict[name].copy()
        dataset_config["sampling_rate"] = sampling_rate
        datasets.append(dataset_config)
        
    return datasets