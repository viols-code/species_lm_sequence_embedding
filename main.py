import os

import torch
from Bio import SeqIO
from transformers import AutoModelForMaskedLM, AutoTokenizer

species_proxy = "kazachstania_africana_cbs_2517_gca_000304475"  # species for the 5' regions by searching K. africana in the special tokens
model_id = "johahi/specieslm-fungi-yeastss-upstream-k1"


def to_kmers(sequence, k=1):
    return [sequence[i : i + k] for i in range(len(sequence) - k + 1)]


def tokenize_for_species(sequence):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return tokenizer(
        species_proxy + " " + " ".join(to_kmers(sequence)), return_tensors="pt"
    )


def get_sequence_embedding(sequence):
    model = AutoModelForMaskedLM.from_pretrained(model_id)
    inputs = tokenize_for_species(sequence)
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states[-4:]  # hidden states is a list of 4
    stacked = torch.stack(
        hidden_states, dim=0
    )  # create a new initial dimension of 4 (4, batch size, seq len and hidden size)
    layer_mean = torch.mean(stacked, dim=0)
    sequence_embedding = torch.mean(layer_mean, dim=1)
    return sequence_embedding


if __name__ == "__main__":
    folder_path = "fasta_files"

    for filename in os.listdir(folder_path):
        if filename.endswith(".fasta"):
            for record in SeqIO.parse(folder_path + "/" + filename, "fasta"):
                print(record.description)
                sequence_embedding = get_sequence_embedding(str(record.seq))
                print(sequence_embedding)
