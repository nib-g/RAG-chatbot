import argparse
import math
from collections import defaultdict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


pairs_sv = [
    ("Vad innebär chunking i RAG?", "Chunking innebär att dela dokument i mindre textdelar."),
    ("Vad innebär chunking i RAG?", "Stockholm är Sveriges huvudstad."),
    ("Vad innebär chunking i RAG?", "Croma är Sveriges huvudstad."),
    ("Vad är embeddings?", "Embeddings är vektorrepresentationer av text."),
    ("Vad är embeddings?", "Stockholm är Sveriges huvudstad."),
    (
        "Vad är embeddings?",
        "Chunking är processen att dela upp en enda lång textsträng, såsom ett kapitel, "
        "i mindre delar som kallas chunks",
    ),
    ("Vad är chunking i RAG?", "Chunking används för att representera text i vektorrum."),
    ("Vad är Stockholm i RAG?", "Stockholm är Sveriges huvudstad."),
]
labels_sv = [1, 0, 0, 1, 0, 0, 0, 0]

# 1 = passagen besvarar hela frågan; 0 = den gör det inte.
# Sidnummer avser fysiska PDF-sidor och etiketterna bör granskas manuellt.
requirements_cases = [
    (
        "What storage limit is specified for the application?",
        [
            ("The application should ideally use less than 10 MB of storage space, with a hard limit of 20 MB.", 1, 1),
            ("The application requires a GPS connection for functionality.", 1, 0),
            ("The system should be accessible to users more than 98% of the time, ideally aiming for 99% or even continuous uptime.", 1, 0),
        ],
    ),
    (
        "What does the requirement say about the number of concurrent users and maximum response time?",
        [
            ("The system must support 10,000 concurrent users with a maximum response time of 2 seconds.", 2, 1),
            ("The average time for the server to respond, over the question testing set, will be less than or equal to 2 seconds", 2, 0),
            ("The connection between the Web API and the programs will use HTTPS, for security.", 2, 0),
        ],
    ),
    (
        "Which protocol is required for the connection between the Web API and the programs?",
        [
            ("The connection between the Web API and the programs will use HTTPS, for security.", 2, 1),
            ("The system shall employ encryption for all privacy-sensitive data at rest to ensure both security and basic functionality.", 2, 0),
            ("The system must support 10,000 concurrent users with a maximum response time of 2 seconds.", 2, 0),
        ],
    ),
    (
        "Must the campus map cover the central train station of Eindhoven?",
        [
            ("The campus map shall cover the central train station of Eindhoven.", 1, 1),
            ("The campus map shall cover the campus of the TU/e.", 1, 0),
            ("The application requires a GPS connection for functionality.", 1, 0),
        ],
    ),
]


def score_pairs(
    name: str, pairs: list[tuple[str, str]], *, custom_model: bool
) -> list[float]:
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        local_files_only=True,
        trust_remote_code=custom_model,
        torch_dtype=torch.float32,
    )
    model.eval()

    if custom_model:
        positions = model.new.embeddings.position_ids[:10]
        if not torch.equal(positions.cpu(), torch.arange(10)):
            raise RuntimeError("Modellens positionsbuffer är felaktig")

    scores = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 4):
            batch = pairs[start:start + 4]
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            if custom_model:
                inputs = {k: v for k, v in inputs.items() if k in {"input_ids", "attention_mask"}}
                logits = model(**inputs, return_dict=True, unpad_inputs=False).logits
            else:
                logits = torch.sigmoid(model(**inputs, return_dict=True).logits)
            batch_scores = logits.reshape(-1).tolist()
            if len(batch_scores) != len(batch):
                raise ValueError(f"{name}: oväntat antal poäng för batchen")
            scores.extend(batch_scores)

    if len(scores) != len(pairs) or not all(math.isfinite(score) for score in scores):
        raise ValueError(f"{name}: ogiltigt antal poäng eller icke-ändliga värden")
    return scores


def report(
    name: str,
    scores: list[float],
    pairs: list[tuple[str, str]],
    labels: list[int],
    pages: list[int] | None = None,
) -> None:
    positives = [score for score, label in zip(scores, labels) if label == 1]
    negatives = [score for score, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        raise ValueError("Testet behöver både relevanta och irrelevanta exempel")

    auc = sum(
        (positive > negative) + 0.5 * (positive == negative)
        for positive in positives
        for negative in negatives
    ) / (len(positives) * len(negatives))

    grouped = defaultdict(list)
    print(f"\n{name}")
    for i, ((question, passage), label, score) in enumerate(
        zip(pairs, labels, scores), 1
    ):
        grouped[question].append((score, label))
        source = f", PDF-sida={pages[i - 1]}" if pages is not None else ""
        print(f"{i}. etikett={label}, poäng={score:.4f}{source} | {question} | {passage}")

    print(f"ROC-AUC över alla par: {auc:.3f}")
    print("Bästa träffen per fråga (endast frågor med minst en relevant passage):")
    for question, items in grouped.items():
        if any(label == 1 for _, label in items):
            best_score = max(score for score, _ in items)
            best_labels = [label for score, label in items if score == best_score]
            print(f"  {question} relevanta i topp: {sum(best_labels)}/{len(best_labels)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jämför rerankers på märkta textpar.")
    parser.add_argument("--dataset", choices=("rag", "requirements"), default="rag")
    args = parser.parse_args()

    if args.dataset == "requirements":
        pairs = [(question, passage) for question, items in requirements_cases for passage, _, _ in items]
        labels = [label for _, items in requirements_cases for _, _, label in items]
        pages = [page for _, items in requirements_cases for _, page, _ in items]
    else:
        pairs, labels, pages = pairs_sv, labels_sv, None

    if len(pairs) != len(labels):
        raise ValueError("Antalet etiketter måste matcha antalet par")

    qnli_scores = score_pairs("cross-encoder/qnli-distilroberta-base", pairs, custom_model=False)
    gte_scores = score_pairs("Alibaba-NLP/gte-multilingual-reranker-base", pairs, custom_model=True)
    report("QNLI (sigmoid)", qnli_scores, pairs, labels, pages)
    report("GTE multilingual (råa poäng)", gte_scores, pairs, labels, pages)
    print("\nPoängskalorna skiljer sig. Jämför rangordningen, inte poängen mellan modeller.")
    print("Frågor utan relevant passage ingår inte i toppträffsbedömningen.")


if __name__ == "__main__":
    main()
