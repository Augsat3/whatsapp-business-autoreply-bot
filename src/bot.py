"""WhatsApp Business auto-reply bot.

A generic intent-classification chatbot for WhatsApp Business:

1. A fine-tuned DistilBERT (or TF-IDF + Logistic Regression) model predicts one of 27
   customer-support intents and a softmax confidence.
2. A confidence router decides what to do:
   - confidence >= auto_reply_threshold -> send the business's reply template (auto-reply)
   - clarify_threshold <= confidence < auto_reply_threshold -> ask the customer to pick
     one of the top-3 intents with WhatsApp interactive reply buttons (clarify)
   - confidence < clarify_threshold -> hand the chat to a human agent (handoff)
3. Replies are filled from config/business_config.json, so any business can reuse the bot
   by editing that one file.

Usage:
    python src/bot.py "where is my order?"
    python src/bot.py --backend tfidf "I want my money back"
    python src/bot.py --webhook examples/sample_webhook_text.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "business_config.json"
DEFAULT_DISTILBERT_DIR = ROOT / "models" / "distilbert_intent"
DEFAULT_TFIDF_PATH = ROOT / "models" / "tfidf_logreg.joblib"
BUTTON_PREFIX = "intent:"


class _SafeDict(dict):
    """Leaves unknown {placeholders} untouched instead of raising KeyError."""

    def __missing__(self, key):
        return "{" + key + "}"


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def normalize_text(text):
    """Lower-case and collapse whitespace (same rule used to de-duplicate the training data)."""
    return " ".join(str(text).lower().split())


ID_PLACEHOLDER = re.compile(r"\{\{\s*(?:Order|Invoice) Number\s*\}\}", re.IGNORECASE)
ID_NUMBER = re.compile(r"#?\d{4,}")


def mask_entities(text):
    """Replace order / invoice numbers with one fixed token ('#12345').

    In the training data, order numbers appear as the placeholder {{Order Number}} while some
    invoice queries contain real digits (e.g. 'bill #12588'). Without masking, a model can learn
    the shortcut 'digits => invoice'. Masking every ID the same way (in training and at
    inference) forces the model to use the words around the number instead.
    """
    text = ID_PLACEHOLDER.sub(" #12345 ", str(text))
    text = ID_NUMBER.sub(" #12345 ", text)
    return " ".join(text.split())


def route_decision(probs, labels, auto_reply_threshold, clarify_threshold, k=3):
    """Turn one probability vector into a routing decision.

    Returns a dict with route ('auto_reply', 'clarify' or 'handoff'), the top intent,
    its confidence and the top-k (intent, probability) candidates.
    """
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)[::-1][:k]
    top_k = [(labels[i], float(probs[i])) for i in order]
    intent, confidence = top_k[0]
    if confidence >= auto_reply_threshold:
        route = "auto_reply"
    elif confidence >= clarify_threshold:
        route = "clarify"
    else:
        route = "handoff"
    return {"route": route, "intent": intent, "confidence": confidence, "top_k": top_k}


class DistilBertIntentModel:
    """Fine-tuned distilbert-base-uncased intent classifier saved by the notebook."""

    def __init__(self, model_dir=DEFAULT_DISTILBERT_DIR, max_length=64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as tf_logging

        tf_logging.set_verbosity_error()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.max_length = max_length
        id2label = self.model.config.id2label
        self.labels = [id2label[i] for i in range(len(id2label))]

    def predict_proba(self, texts):
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return self.torch.softmax(logits, dim=-1).numpy()


class TfidfIntentModel:
    """TF-IDF + multinomial Logistic Regression pipeline saved by the notebook."""

    def __init__(self, path=DEFAULT_TFIDF_PATH, label_names=None):
        import joblib

        self.pipeline = joblib.load(path)
        classes = list(self.pipeline.classes_)
        # The notebook trains on integer ids that follow alphabetical intent order
        # (labels = sorted(df['intent'].unique())), so map them back to intent names.
        if label_names is not None and all(isinstance(c, (int, np.integer)) for c in classes):
            self.labels = [label_names[int(c)] for c in classes]
        else:
            self.labels = [str(c) for c in classes]

    def predict_proba(self, texts):
        return self.pipeline.predict_proba(list(texts))


class WhatsAppAutoReplyBot:
    """Generic, config-driven auto-reply bot for WhatsApp Business."""

    def __init__(self, config_path=DEFAULT_CONFIG, backend="distilbert", model=None):
        self.config = load_config(config_path)
        self.backend = backend
        if model is not None:
            self.model = model
        elif backend == "distilbert":
            self.model = DistilBertIntentModel()
        elif backend == "tfidf":
            self.model = TfidfIntentModel(label_names=sorted(self.config["templates"]))
        else:
            raise ValueError("backend must be 'distilbert' or 'tfidf'")
        th = self.config["thresholds"][backend]
        self.auto_reply_threshold = float(th["auto_reply_threshold"])
        self.clarify_threshold = float(th["clarify_threshold"])
        self.greetings = {normalize_text(g) for g in self.config.get("greetings", [])}
        self.always_handoff = set(self.config.get("always_handoff_intents", []))

    def fill(self, template):
        return template.format_map(_SafeDict(self.config["business"]))

    def reply_for_intent(self, intent):
        return self.fill(self.config["templates"][intent])

    def reply(self, message):
        """Return the routing decision and reply text for one customer message."""
        clean = normalize_text(re.sub(r"[!.?,]+$", "", str(message).strip()))
        if clean in self.greetings:
            return {"route": "greeting", "intent": None, "confidence": None, "top_k": [],
                    "reply": self.fill(self.config["messages"]["greeting"])}
        probs = self.model.predict_proba([mask_entities(message)])[0]
        decision = route_decision(probs, self.model.labels, self.auto_reply_threshold,
                                  self.clarify_threshold)
        if decision["route"] == "auto_reply" and decision["intent"] in self.always_handoff:
            decision["route"] = "handoff"
            decision["reply"] = self.reply_for_intent(decision["intent"])
        elif decision["route"] == "auto_reply":
            decision["reply"] = self.reply_for_intent(decision["intent"])
        elif decision["route"] == "clarify":
            decision["reply"] = self.fill(self.config["messages"]["clarify"])
        else:
            decision["reply"] = self.fill(self.config["messages"]["handoff"])
        return decision

    def button_title(self, intent):
        return self.config["intent_labels"].get(intent, intent.replace("_", " "))[:20]


def _text_message(to, body):
    return {"messaging_product": "whatsapp", "recipient_type": "individual", "to": to,
            "type": "text", "text": {"preview_url": False, "body": body}}


def _button_message(to, body, buttons):
    return {"messaging_product": "whatsapp", "recipient_type": "individual", "to": to,
            "type": "interactive",
            "interactive": {"type": "button", "body": {"text": body},
                            "action": {"buttons": [{"type": "reply", "reply": b} for b in buttons]}}}


_DEFAULT_BOT = None


def handle_whatsapp_webhook(payload, bot=None):
    """Adapter for Meta WhatsApp Business Cloud API webhook payloads.

    Reads every incoming customer message in the payload and returns a list of results.
    Each result has the routing decision plus 'reply', a JSON body ready to POST to
    https://graph.facebook.com/<version>/<PHONE_NUMBER_ID>/messages:
      - auto_reply / greeting -> text message with the filled template
      - clarify               -> interactive message with up to 3 reply buttons
      - handoff               -> text message telling the customer a human will reply
    A tapped clarification button (interactive button_reply with id 'intent:<name>')
    is answered with that intent's template directly. Status-only payloads return [].
    """
    global _DEFAULT_BOT
    if bot is None:
        if _DEFAULT_BOT is None:
            _DEFAULT_BOT = WhatsAppAutoReplyBot()
        bot = _DEFAULT_BOT
    results = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                sender = msg.get("from", "")
                base = {"message_id": msg.get("id"), "from": sender, "type": msg.get("type")}
                if msg.get("type") == "text":
                    text = msg.get("text", {}).get("body", "")
                    d = bot.reply(text)
                    if d["route"] == "clarify":
                        buttons = [{"id": BUTTON_PREFIX + name, "title": bot.button_title(name)}
                                   for name, _ in d["top_k"][:3]]
                        out = _button_message(sender, d["reply"], buttons)
                    else:
                        out = _text_message(sender, d["reply"])
                    conf = None if d["confidence"] is None else round(d["confidence"], 2)
                    results.append({**base, "text": text, "route": d["route"], "intent": d["intent"],
                                    "confidence": conf, "reply": out})
                elif msg.get("type") == "interactive":
                    button = msg.get("interactive", {}).get("button_reply", {})
                    bid = button.get("id", "")
                    if bid.startswith(BUTTON_PREFIX) and bid[len(BUTTON_PREFIX):] in bot.config["templates"]:
                        intent = bid[len(BUTTON_PREFIX):]
                        route = "handoff" if intent in bot.always_handoff else "button_reply"
                        body = bot.reply_for_intent(intent)
                    else:
                        intent, route = None, "handoff"
                        body = bot.fill(bot.config["messages"]["handoff"])
                    results.append({**base, "text": button.get("title"), "route": route,
                                    "intent": intent, "confidence": None,
                                    "reply": _text_message(sender, body)})
                else:
                    results.append({**base, "text": None, "route": "handoff", "intent": None,
                                    "confidence": None,
                                    "reply": _text_message(sender, bot.fill(bot.config["messages"]["handoff"]))})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="WhatsApp Business auto-reply bot")
    parser.add_argument("message", nargs="*", help="customer message(s) to answer")
    parser.add_argument("--backend", choices=["distilbert", "tfidf"], default="distilbert")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--webhook", help="path to a WhatsApp Cloud API webhook JSON payload")
    args = parser.parse_args(argv)

    bot = WhatsAppAutoReplyBot(config_path=args.config, backend=args.backend)
    if args.webhook:
        with open(args.webhook, encoding="utf-8") as f:
            payload = json.load(f)
        print(json.dumps(handle_whatsapp_webhook(payload, bot=bot), indent=2, ensure_ascii=False))
        return
    if not args.message:
        parser.error("give a message or --webhook")
    for message in args.message:
        d = bot.reply(message)
        conf = "n/a" if d["confidence"] is None else f"{d['confidence']:.2f}"
        top = ", ".join(f"{n} {p:.2f}" for n, p in d["top_k"])
        print(f"Message   : {message}")
        print(f"Route     : {d['route']}  |  intent: {d['intent']}  |  confidence: {conf}")
        if top:
            print(f"Top-3     : {top}")
        print(f"Reply     : {d['reply']}")
        if d["route"] == "clarify":
            print(f"Buttons   : {[bot.button_title(n) for n, _ in d['top_k'][:3]]}")
        print("-" * 70)


if __name__ == "__main__":
    sys.exit(main())
