from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
import torch
import pandas as pd

class Dataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

# Carregar dados
path = 'data/synthetic_samples.csv'
df = pd.read_csv(path)
texts = df['texto'].tolist()
labels = df['label'].tolist()

# Tokenizacao
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
encodings = tokenizer(texts, truncation=True, padding=True)

# Separar treino e teste
X_train_enc, X_test_enc, y_train, y_test = train_test_split(encodings, labels, test_size=0.2)
train_dataset = Dataset(X_train_enc, y_train)
test_dataset = Dataset(X_test_enc, y_test)

# Modelo
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# Treinamento
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    warmup_steps=10,
    evaluation_strategy="epoch",
    logging_dir='./logs',
    logging_steps=10,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

trainer.train()
model.save_pretrained("modelo_bert")
tokenizer.save_pretrained("modelo_bert")
