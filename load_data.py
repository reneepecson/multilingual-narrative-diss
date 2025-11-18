import pandas as pd
from pathlib import Path

# load training documents (working on english for now)

train_docs_dir = Path("../data/target_4_December_release/EN/raw-documents")

print("Reading training documents from:", train_docs_dir)

train_docs = []
for file in train_docs_dir.glob("*.txt"):
    doc_id = file.stem
    text = file.read_text(encoding="utf-8")
    train_docs.append({'doc_id': doc_id, 'text': text})

train_docs_df = pd.DataFrame(train_docs)
print("\nTraining Documents: ")
print(train_docs_df.head())

# load training labels
train_labels_path = Path('../data/target_4_December_release/EN/subtask-2-annotations.txt')
print("\nReading training labels from:", train_labels_path)

# file doesn't have header row so we have to tell pandas explicitly
train_labels_df = pd.read_csv (
    train_labels_path, 
    sep='\t',
    header=None,
    names=["filename","label_code","label_text"]
)

# remove .txt from filename to match doc_id
train_labels_df['doc_id'] = train_labels_df['filename'].str.replace('.txt', '', regex=False)

print("\nTraining labels: ")
print(train_labels_df.head())

# merge documents with labels
train_df = train_docs_df.merge(train_labels_df, on="doc_id")
print(train_df.head())

print("shape: ", train_df.shape)
print("\n Unique labels: ", train_df['label_text'].nunique())
print("\nExample labels: ",train_df['label_text'].unique()[:10])

