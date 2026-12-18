# WhatsApp Business Auto-Reply Chatbot (Intent Classification: TF-IDF vs DistilBERT)

A **generic, config-driven auto-reply engine for WhatsApp Business**. It reads a customer message, predicts one of **27 customer-support intents** (track order, refund, cancel, payment issue, talk to a human, ...), and a **confidence router** decides whether to:

1. **Auto-reply** with the business's own reply template (high confidence),
2. **Clarify** by sending WhatsApp interactive reply buttons with the top-3 intents (medium confidence), or
3. **Hand off** the chat to a human agent (low confidence or out-of-scope).

Everything business-specific (name, hours, links, policies, reply wording, thresholds) lives in one file: [`config/business_config.json`](config/business_config.json). A webhook adapter turns Meta **WhatsApp Business Cloud API** payloads into ready-to-send reply JSON.

**Author:** Aravinth Rajendran · [github.com/Augsat3](https://github.com/Augsat3)

---

## Problem

Small businesses answer the same WhatsApp questions all day. A good auto-reply bot must (a) understand many phrasings and typos, (b) **never invent** policies or links, and (c) know when it is unsure and pass the chat to a person. This project builds and evaluates such a bot with real, reproducible numbers.

## Dataset

| Item | Details |
|---|---|
| Main data | [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0) |
| Size | 26,872 customer queries, 27 intents, 11 categories |
| Used columns | `instruction` (customer message) → `intent` (label) |
| Out-of-scope data | 1,350 `oos` queries from [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) ("plus" config, CC BY 3.0), **never used for training**: 350 for threshold calibration, 1,000 for testing |

Both datasets download automatically through Hugging Face `datasets` (see [data/README.md](data/README.md)).

## Data Cleaning (remove or flag, never cap)

| Check | Result | Action |
|---|---:|---|
| Missing values / empty queries | 0 / 0 | – |
| Exact duplicate queries | 2,237 | Removed (see below) |
| Duplicates after lower-casing + whitespace normalisation | 2,598 | Removed (see below) |
| Conflicting duplicates (same text, different intent) | 0 | Would be removed |
| Raw ID numbers (4+ digits) | 1,078 queries, ~0.5 of `check_invoice` / `get_invoice` | **Masked** to `#12345` |
| `{{Order Number}}` / `{{Invoice Number}}` placeholders | – | **Masked** to `#12345` |
| Normalised duplicates **after masking** | **2,810** | **Removed** |
| Other `{{...}}` placeholders (e.g. `{{Person Name}}`) | 4,247 rows | Flagged, kept |
| 1–2 word queries | 89 rows | Flagged, kept |
| **Rows after cleaning** | **24,062** | |

**Why mask IDs?** In the raw data, order numbers are mostly the placeholder `{{Order Number}}`, while about half of the invoice queries contain real digits (e.g. *"bill #12588"*). An early version learned the shortcut *digits → invoice* and answered *"where is my order #48213?"* with `check_invoice` (0.99 confidence). The same `mask_entities()` function now runs in training **and** in the live bot.

**Splits (stratified, seed 42, 0 overlap between all splits):**

| Split | Rows |
|---|---:|
| Train (full) | 19,249 |
| Train (matched subset for DistilBERT, up to 400 per intent) | 10,742 |
| Validation | 2,406 |
| Test (same for every model) | 2,407 |

## Approach

- **Baseline:** TF-IDF (word 1–2-grams, sublinear TF) + multinomial Logistic Regression, C chosen on validation Macro-F1. Trained on both the full train split and the matched subset.
- **Transformer:** `distilbert-base-uncased` fine-tuned for 27 labels on CPU (MAX_LENGTH 64; the longest query is 32 tokens), AdamW 5e-5, linear warm-up, 3 epochs, best validation epoch restored. Fine-tuning took **6.28 minutes** on an 8-core CPU.

## Results (same 2,407 test queries)

| Model | Train rows | Accuracy | Macro-F1 | Weighted-F1 | Top-3 Accuracy | Test errors |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogReg (full train) | 19,249 | 0.99 | 0.99 | 0.99 | 1.00 | 25 |
| TF-IDF + LogReg (matched train) | 10,742 | 0.99 | 0.99 | 0.99 | 1.00 | 29 |
| **DistilBERT fine-tuned (matched train)** | 10,742 | **1.00** | **0.99** | **1.00** | **1.00** | **11** |

On the apples-to-apples matched split, DistilBERT cut test errors from 29 to 11. Most remaining confusions are between closely related intents (`cancel_order` vs `change_order`, `check_invoice` vs `get_invoice`). The Bitext queries are template-generated, so real WhatsApp traffic will be harder than these scores suggest.

## Confidence Routing and Human Handoff

On in-scope validation data both models are almost always right, so thresholds are calibrated against **out-of-scope** messages too (validation data only, never the test set):

- `auto_reply_threshold`: lowest threshold with ≥ 0.99 in-scope auto-reply accuracy **and** ≤ 5% of OOS calibration queries auto-replied.
- `clarify_threshold`: lowest threshold below that with ≤ 30% of OOS calibration queries reaching clarify or auto-reply. Below it → human.

| Model | auto / clarify thresholds | In-scope auto-reply rate | Auto-reply accuracy | Clarify rate | Handoff rate | OOS auto-reply | OOS clarify | OOS handoff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DistilBERT | 0.96 / 0.72 | 0.99 | 1.00 | 0.01 | 0.00 | 0.08 | 0.26 | 0.66 |
| TF-IDF (full train) | 0.88 / 0.44 | 0.96 | 1.00 | 0.03 | 0.00 | 0.07 | 0.32 | 0.61 |

All 11 DistilBERT test errors had confidence below 0.96, so they were routed to **clarify or handoff** instead of a wrong auto-reply. The `contact_human_agent` intent always hands off.

**Known limitation:** a closed-set classifier always picks one of its 27 intents. 8% of the OOS test queries still got an auto-reply (for example *"what's the weather in Coimbatore today?"* → `delivery_period`, 0.97). Next steps: a trained `out_of_scope` class, temperature scaling, and logging real chats.

## Customise for Any Business

Edit [`config/business_config.json`](config/business_config.json) – no Python changes needed:

```json
{
  "business": {
    "business_name": "Acme Store",
    "support_hours": "Mon-Sat, 9:00 AM - 7:00 PM IST",
    "support_email": "support@acmestore.example",
    "tracking_url": "https://acmestore.example/track",
    "refund_policy_url": "https://acmestore.example/refund-policy"
  },
  "thresholds": { "distilbert": { "auto_reply_threshold": 0.96, "clarify_threshold": 0.72 } },
  "always_handoff_intents": ["contact_human_agent"],
  "templates": {
    "track_order": "You can track your order at {tracking_url} using your order number. Standard delivery takes {delivery_time}."
  }
}
```

- `business`: any key here can be used as a `{placeholder}` in templates and messages.
- `templates`: one reply for each of the 27 intents.
- `messages`: greeting, clarification, handoff and out-of-scope fallback text.
- `intent_labels`: button titles (max 20 characters, a WhatsApp limit).
- `thresholds`: written by the notebook after calibration; re-run it to recalibrate.

## WhatsApp Cloud API Webhook Usage

```python
from src.bot import WhatsAppAutoReplyBot, handle_whatsapp_webhook

bot = WhatsAppAutoReplyBot(backend="distilbert")      # or backend="tfidf"
results = handle_whatsapp_webhook(payload, bot=bot)   # payload = JSON Meta POSTs to your webhook
for r in results:
    reply_json = r["reply"]   # POST to https://graph.facebook.com/<version>/<PHONE_NUMBER_ID>/messages
```

Real output for [`examples/sample_webhook_text.json`](examples/sample_webhook_text.json):

| Incoming message | Route | Intent | Confidence | Reply type |
|---|---|---|---:|---|
| hi where is my order #48213? its been a week | auto_reply | track_order | 0.98 | text |
| i want my money back | auto_reply | get_refund | 1.00 | text |
| what's the weather in Coimbatore today? | auto_reply | delivery_period | 0.97 | text (out-of-scope miss) |
| I have a problem with my account | clarify | delete_account | 0.76 | interactive (3 buttons) |

The clarify reply is an interactive button message:

```json
{"messaging_product": "whatsapp", "recipient_type": "individual", "to": "919876543210", "type": "interactive",
 "interactive": {"type": "button",
   "body": {"text": "Sorry, I want to be sure I understood. Did you mean one of these?"},
   "action": {"buttons": [
     {"type": "reply", "reply": {"id": "intent:delete_account", "title": "Delete account"}},
     {"type": "reply", "reply": {"id": "intent:switch_account", "title": "Switch account"}},
     {"type": "reply", "reply": {"id": "intent:edit_account", "title": "Edit account"}}]}}}
```

When the customer taps a button, the webhook delivers `interactive.button_reply.id = "intent:<name>"` and the bot answers with that intent's template ([`examples/sample_webhook_button.json`](examples/sample_webhook_button.json)). Status-only webhooks (sent / delivered / read) return `[]`. This project builds the reply JSON only; webhook verification, signature checks and sending with an access token are left to your server.

## Command-Line Demo

```bash
python src/bot.py "Where is my order #48213? It's been a week" "I want to talk to a real person"
python src/bot.py --backend tfidf "I want my money back"
python src/bot.py --webhook examples/sample_webhook_text.json
```

Real DistilBERT output (abridged):

| Message | Route | Intent | Confidence |
|---|---|---|---:|
| Where is my order #48213? It's been a week | auto_reply | track_order | 0.98 |
| I want a refund for my damaged shoes | clarify | get_refund | 0.88 |
| please cancel my order | auto_reply | cancel_order | 1.00 |
| how much do you charge for shipping? | handoff | delivery_options | 0.67 |
| I want to talk to a real person | handoff | contact_human_agent | 1.00 |
| I have a problem with my account | clarify | delete_account | 0.76 |
| tell me a joke | clarify | place_order | 0.82 |
| what's the weather in Coimbatore today? | auto_reply | delivery_period | 0.97 |
| hi | greeting | – | – |

## Project Structure

```
whatsapp-business-autoreply-bot/
├── whatsapp_business_autoreply.ipynb   # full analysis: data checks, models, routing, error analysis
├── config/
│   └── business_config.json            # business profile, 27 reply templates, thresholds
├── src/
│   ├── __init__.py
│   └── bot.py                          # WhatsAppAutoReplyBot, handle_whatsapp_webhook, CLI
├── examples/
│   ├── sample_webhook_text.json        # WhatsApp Cloud API text-message payload
│   └── sample_webhook_button.json      # WhatsApp Cloud API button-reply payload
├── data/
│   └── README.md                       # dataset source, license, citation
├── requirements.txt
└── .gitignore
```

`models/` (fine-tuned DistilBERT + TF-IDF pipeline) is created by the notebook and is not stored in git.

## How to Run

```bash
git clone https://github.com/Augsat3/whatsapp-business-autoreply-bot.git
cd whatsapp-business-autoreply-bot
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Train both models, calibrate thresholds and save to models/ (about 10-15 minutes on CPU)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 whatsapp_business_autoreply.ipynb

# 2) Try the bot
python src/bot.py "where is my order?"
python src/bot.py --webhook examples/sample_webhook_text.json
```

Tested with Python 3.13, PyTorch 2.16 (CPU), Transformers 5.27 and scikit-learn 1.10.

## Acknowledgements

- Bitext Innovations, *Bitext Customer Support LLM Chatbot Training Dataset* (CDLA-Sharing-1.0).
- Larson et al. (2019), *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction* (CLINC150, CC BY 3.0).
- Sanh et al. (2019), *DistilBERT, a distilled version of BERT*.
