# Data

## Source

**Bitext - Customer Service Tagged Training Dataset for LLM-based Virtual Assistants**
Hugging Face: [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

- 26,872 customer queries ('instruction') labelled with 27 intents ('intent') in 11 categories ('category')
- Also contains a sample agent 'response' and linguistic variation 'flags' (typos, colloquial language, offensive language, etc.); this project uses only 'instruction' and 'intent'
- Entity values are masked with placeholders such as {{Order Number}} and {{Person Name}}

## License

Community Data License Agreement - Sharing, Version 1.0 (CDLA-Sharing-1.0), as stated on the dataset card. Please read the dataset card for the full terms before reusing the data.

## Citation

Bitext Innovations. *Bitext Customer Support LLM Chatbot Training Dataset*. Hugging Face Hub, 2023. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

## Automatic download

No data file is stored in this repository. The notebook downloads the dataset automatically on first run:

```python
from datasets import load_dataset
raw = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
```

The files are cached by Hugging Face (by default in ~/.cache/huggingface). Any CSV/Parquet exports you save in this folder are ignored by git.

## Out-of-scope test data (CLINC150)

Out-of-scope (OOS) queries come from **CLINC150** ([clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos), "plus" configuration), license **CC BY 3.0**. Only its "oos" class is used, and never for training: 250 (train) + 100 (validation) queries for threshold calibration and 1,000 (test) queries for the final routing report. Downloaded automatically with:

```python
clinc = load_dataset("clinc/clinc_oos", "plus")
```

Citation: Stefan Larson et al. *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction.* EMNLP-IJCNLP 2019.
