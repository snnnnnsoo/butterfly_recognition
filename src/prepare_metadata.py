from pathlib import Path
import yaml
import pandas as pd
def check_duplicates(df, columns):
    print(f"Дубликаты полных строк {df.duplicated().sum()}")
    for column in columns:
        print(f"Дубликаты {column} {df[column].duplicated().sum()}")

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

directory = Path("data/metadata")
seed = params["prepare_metadata"]["seed"]
samples_per_class = params["prepare_metadata"]["samples_per_class"]
columns = params["prepare_metadata"]["columns"]

df_list = []
for csv_path in sorted(directory.glob("*.csv")):
    df_part = pd.read_csv(csv_path, usecols=columns)
    df_list.append(df_part)

df = pd.concat(df_list, ignore_index=True)
df["scientific_name"] = df["scientific_name"].str.split().str[0:2].str.join(" ")
df["observation_url"] = "https://www.inaturalist.org/observations/" + df['id'].astype(str)
df = df.groupby("scientific_name").sample(n = samples_per_class, random_state = seed).reset_index(drop=True)

output_dir = Path("data/processed")
output_file = output_dir / "metadata.csv"
Path.mkdir(output_dir, parents=True, exist_ok=True)
df.to_csv(output_file,index=False)