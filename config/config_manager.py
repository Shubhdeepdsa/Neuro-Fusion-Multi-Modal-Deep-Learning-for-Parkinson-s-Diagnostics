import yaml
import os


def load_config(yaml_path="dataset_config.yaml"):
    with open(yaml_path, "r") as file:
        return yaml.safe_load(file)


def get_kaggle_image_paths(config):
    """
    Parses the YAML to get all training image paths and labels for the Image Branch.
    """
    base_path = config["datasets"]["kaggle_hand_drawing"]["base_path"]
    # Using the alternate structure defined in your YAML
    struct = config["datasets"]["kaggle_hand_drawing"]["alternate_structure"]

    image_paths = []
    labels = []

    # Target Spiral Training Data
    spiral_train = os.path.join(base_path, struct["spiral"]["training"])

    # 0 for Healthy, 1 for Parkinson
    categories = {"healthy": 0, "parkinson": 1}

    for category, label in categories.items():
        folder_path = os.path.join(spiral_train, category)
        if os.path.exists(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith(".png"):
                    image_paths.append(os.path.join(folder_path, file))
                    labels.append(label)

    return image_paths, labels


def get_gait_file_paths(config):
    """
    Parses the YAML to get all gait text files and their corresponding labels.
    Uses the naming convention (Co = Control/0, Pt = Patient/1).
    Ignores metadata .txt files.
    """
    base_path = config["datasets"]["gait_in_parkinsons"]["base_path"]

    file_paths = []
    labels = []

    if os.path.exists(base_path):
        for file in os.listdir(base_path):
            if file.endswith(".txt"):
                # Check for 'Co' or 'Pt' BEFORE appending the path
                if "Co" in file:
                    file_paths.append(os.path.join(base_path, file))
                    labels.append(0)  # Healthy Control
                elif "Pt" in file:
                    file_paths.append(os.path.join(base_path, file))
                    labels.append(1)  # PD Patient
                else:
                    # Silently ignore format.txt, demographics.txt, etc.
                    pass

    return file_paths, labels


# --- Quick Test ---
if __name__ == "__main__":
    config = load_config(
        "dataset_config.yaml"
    )  # Make sure this matches your YAML filename
    paths, labels = get_kaggle_image_paths(config)
    print(f"✅ YAML Parsed successfully! Found {len(paths)} spiral images.")
