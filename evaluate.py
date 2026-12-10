"""
evaluate.py - measure how good the RAG pipeline is on a fixed set of questions.

Three levels, from cheap to expensive:

  1. Retrieval (default)   Free and fast, no API call.
                           "Does the right passage come back from ChromaDB?"
                           -> Hit@k, MRR, page recall
  2. --generate            Calls your LLM for every question.
                           -> does the answer cite the right page?
                           -> does it refuse out-of-scope questions?
  3. --judge               Asks the LLM to grade each answer against the reference.
                           -> correctness (0-2) and groundedness

Examples (run from the project folder, after indexing the course in the app):
  python evaluate.py --course "culture digitale"
  python evaluate.py --course "culture digitale" --generate --judge --sleep 5
  python evaluate.py --course "culture digitale" --generate --limit 5
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import rag

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DEFAULT_DATASET = Path(__file__).parent / "eval_questions.json"
OVERLAP_THRESHOLD = 0.7   # a chunk "contains" a gold passage if 70% of its 4-word shingles are in it
SHINGLE = 4
MIN_SHINGLES = 3          # ignore tiny chunks for the content match (too easy to match by chance)

# Phrases that show the model said "this is not in the course" (French + English).
REFUSAL_PATTERN = re.compile(
    r"ne contien(?:t|nent) pas|ne figur(?:e|ent) pas|n['’]est pas (?:mentionn|abord|présent|précis|dans|couvert|fourni)"
    r"|ne sont pas (?:mentionn|abord|présent|précis|dans|couvert|fourni)|pas d['’]informations?|aucune information"
    r"|pas assez d['’]informations?|n['’]apparaît pas|ne (?:peux|peut|pouvons) pas (?:répondre|trouver)"
    r"|je ne (?:sais|trouve) pas|not (?:contain|mention|provided|covered|in the)|no information"
    r"|cannot (?:find|answer)|can['’]t (?:find|answer)|doesn['’]t (?:contain|mention)|does not (?:contain|mention)",
    re.IGNORECASE,
)

JUDGE_PROMPT = """You are a strict grader for a course Q&A system.
You receive a QUESTION, the REFERENCE answer (ground truth taken from the course),
the CANDIDATE answer, and the CONTEXT passages the system retrieved.

Grade the candidate:
- correctness: 2 = matches the reference (all key points, no contradiction)
               1 = partially correct or missing important points
               0 = wrong, contradicts the reference, or says the information is unavailable
- grounded: true if every claim in the candidate is supported by the CONTEXT passages,
            false if it adds facts that are not in them

Reply with ONLY a JSON object, nothing else:
{"correctness": 0, "grounded": true, "reason": "<one short sentence>"}"""


# ----------------------------------------------------------------------------
# Matching a retrieved chunk to a gold passage
# ----------------------------------------------------------------------------
def norm_name(name):
    """'courS FP MASTER partie 3.pdf' and 'courS_FP_MASTER_partie_3.pdf' -> same key."""
    return re.sub(r"[^a-z0-9]", "", Path(name).stem.lower())


def shingles(text, n=SHINGLE):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def matches(chunk, gold):
    """A chunk is relevant to a gold passage if
       (a) it comes from the same file and page, OR
       (b) its text is (almost) contained in the gold page.
    Rule (b) keeps the score fair when the same slides exist in two PDFs
    (e.g. a 'PARTIE 1' file and a 'PARTIE 1 ET 2' file) or when file names differ."""
    if norm_name(chunk["source"]) == norm_name(gold["source"]) and chunk["page"] == gold["page"]:
        return True
    sh = shingles(chunk["text"])
    if len(sh) < MIN_SHINGLES:
        return False
    return len(sh & gold["_shingles"]) / len(sh) >= OVERLAP_THRESHOLD


def retrieval_metrics(chunks, gold, ks):
    relevant = [any(matches(c, g) for g in gold) for c in chunks]
    first = next((i + 1 for i, r in enumerate(relevant) if r), None)
    out = {"first_rank": first, "rr": (1.0 / first) if first else 0.0}
    for k in ks:
        out[f"hit@{k}"] = 1.0 if first and first <= k else 0.0
        covered = sum(any(matches(c, g) for c in chunks[:k]) for g in gold)
        out[f"page_recall@{k}"] = covered / len(gold)  # matters for multi-page answers
    return out, relevant


# ----------------------------------------------------------------------------
# Answer-level checks
# ----------------------------------------------------------------------------
def cited_pages(answer):
    """Pages cited like [file.pdf p.12] or [file.pdf p.12, p.13]."""
    pages = set()
    for group in re.findall(r"\[([^\]]+)\]", answer):
        pages.update(int(n) for n in re.findall(r"\b(?:p\.?|pages?)\s*(\d+)", group, flags=re.I))
    return pages


def is_refusal(answer):
    return bool(REFUSAL_PATTERN.search(answer))


def with_retry(fn, sleep, tries=4):
    """Free API tiers rate-limit often (HTTP 429): wait and try again."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            limited = getattr(e, "status_code", None) == 429 or "429" in str(e) or "rate" in str(e).lower()
            if not limited or attempt == tries:
                raise
            wait = max(sleep, 5) * attempt * 2
            print(f"      rate limit hit, waiting {wait:.0f}s (try {attempt}/{tries - 1})")
            time.sleep(wait)


def generate_answer(course, question, sleep):
    def run():
        passages, stream = rag.answer(course, question)
        return passages, "".join(rag.stream_text(stream)).strip()
    return with_retry(run, sleep)


def judge_answer(question, reference, answer, passages, sleep):
    context = "\n\n".join(f"[{p['source']} p.{p['page']}]\n{p['text']}" for p in passages)
    user = (f"QUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\n"
            f"CANDIDATE:\n{answer}\n\nCONTEXT:\n{context}")

    def run():
        reply = rag.get_llm().chat.completions.create(
            model=os.getenv("LLM_MODEL"),
            messages=[{"role": "system", "content": JUDGE_PROMPT},
                      {"role": "user", "content": user}],
            temperature=0,
        )
        return reply.choices[0].message.content or ""

    raw = with_retry(run, sleep)
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(match.group(0))
        return {"correctness": int(data["correctness"]),
                "grounded": bool(data["grounded"]),
                "reason": str(data.get("reason", ""))}
    except Exception:  # noqa: BLE001
        return {"correctness": None, "grounded": None, "reason": f"unparseable judge reply: {raw[:80]}"}


# ----------------------------------------------------------------------------
# Helpers for the report
# ----------------------------------------------------------------------------
def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def pct(x):
    return f"{100 * x:5.1f}%"


def indexed_sources(course):
    collection = rag.get_db().get_collection(rag.collection_name(course))
    counts = defaultdict(int)
    for meta in collection.get(include=["metadatas"])["metadatas"]:
        counts[meta["source"]] += 1
    return dict(counts)


def short(text, n=70):
    return " ".join(text.split())[:n]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the course RAG pipeline.")
    p.add_argument("--course", default="culture digitale", help="course folder name")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET), help="path to eval_questions.json")
    p.add_argument("--generate", action="store_true", help="also call the LLM to answer each question")
    p.add_argument("--judge", action="store_true", help="also grade answers with the LLM (implies --generate)")
    p.add_argument("--limit", type=int, default=0, help="only run the first N answerable questions")
    p.add_argument("--k-max", type=int, default=10, help="how many chunks to retrieve for the metrics")
    p.add_argument("--sleep", type=float, default=4.0, help="seconds to wait between API calls")
    p.add_argument("--out", default="eval_results", help="folder for the saved reports")
    return p.parse_args()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    args = parse_args()
    if args.judge:
        args.generate = True
    ks = [k for k in (1, 3, 5, 10) if k <= args.k_max]
    main_k = 5 if 5 in ks else ks[-1]

    # ---- load dataset and check the course is ready ----
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions = data["questions"][: args.limit] if args.limit else data["questions"]
    out_of_scope = data.get("unanswerable", []) if args.generate else []
    for q in questions:
        for g in q["gold"]:
            g["_shingles"] = shingles(g["text"])

    courses = rag.list_courses()
    if args.course not in courses:
        sys.exit(f"Course '{args.course}' not found. Available: {courses}")
    if rag.indexed_chunks(args.course) == 0:
        sys.exit("This course is not indexed yet. Open the app and click 'Index PDFs' first.")

    sources = indexed_sources(args.course)
    print(f"\nCourse: {args.course}")
    print("Indexed files:")
    for name, count in sorted(sources.items()):
        print(f"   {count:5d} chunks  {name}")
    known = {norm_name(n) for n in sources}
    missing = {g["source"] for q in questions for g in q["gold"] if norm_name(g["source"]) not in known}
    if missing:
        print("Note: these dataset files are not in your index by name, so matching falls back to"
              f" passage content only: {sorted(missing)}")
    print(f"Questions: {len(questions)} answerable" + (f" + {len(out_of_scope)} out-of-scope" if out_of_scope else ""))
    if args.generate:
        print(f"LLM: {os.getenv('LLM_MODEL')}  (sleep {args.sleep}s between calls)")
    print()

    # ---- run every answerable question ----
    records = []
    for i, q in enumerate(questions, 1):
        t0 = time.perf_counter()
        chunks = rag.retrieve(args.course, q["question"], k=args.k_max)
        retrieval_time = time.perf_counter() - t0

        metrics, relevant = retrieval_metrics(chunks, q["gold"], ks)
        rec = {
            "id": q["id"], "type": q["type"], "question": q["question"],
            "reference_answer": q["reference_answer"],
            "gold": [{"source": g["source"], "page": g["page"]} for g in q["gold"]],
            **metrics,
            "retrieval_time": round(retrieval_time, 3),
            "retrieved": [{"rank": r + 1, "source": c["source"], "page": c["page"],
                           "relevant": relevant[r], "snippet": short(c["text"], 120)}
                          for r, c in enumerate(chunks)],
        }

        generation_time = None
        judge_time = None
        if args.generate:
            t1 = time.perf_counter()
            passages, answer = generate_answer(args.course, q["question"], args.sleep)
            generation_time = time.perf_counter() - t1
            pages = cited_pages(answer)
            rec.update({
                "answer": answer,
                "cited_pages": sorted(pages),
                "has_citation": bool(pages),
                "cites_gold_page": bool(pages & {g["page"] for g in q["gold"]}),
                "refused": is_refusal(answer),
                "generation_time": round(generation_time, 3),
            })
            time.sleep(args.sleep)
            if args.judge:
                t2 = time.perf_counter()
                rec.update(judge_answer(q["question"], q["reference_answer"], answer, passages, args.sleep))
                judge_time = time.perf_counter() - t2
                rec["judge_time"] = round(judge_time, 3)
            time.sleep(args.sleep)
        else:
            rec["generation_time"] = None
            rec["judge_time"] = None

        records.append(rec)
        rank = rec["first_rank"] or "-"
        flag = "ok  " if rec["first_rank"] and rec["first_rank"] <= main_k else "MISS"
        extra = f"  correct={rec['correctness']}" if args.judge else ""
        print(f"[{i:2d}/{len(questions)}] {q['id']} {flag} rank={rank!s:>2}{extra}  {short(q['question'], 60)}")

    # ---- run out-of-scope questions (should be refused) ----
    oos_records = []
    for q in out_of_scope:
        passages, answer = generate_answer(args.course, q["question"], args.sleep)
        oos_records.append({"id": q["id"], "question": q["question"], "answer": answer,
                            "refused": is_refusal(answer)})
        time.sleep(args.sleep)
        print(f"[out-of-scope] {q['id']} {'refused' if oos_records[-1]['refused'] else 'ANSWERED'}  {short(q['question'], 60)}")

    # ---- summary ----
    summary = {"questions": len(records)}
    for k in ks:
        summary[f"hit@{k}"] = mean([r[f"hit@{k}"] for r in records])
        summary[f"page_recall@{k}"] = mean([r[f"page_recall@{k}"] for r in records])
    summary["mrr"] = mean([r["rr"] for r in records])
    summary["avg_retrieval_time"] = mean([r["retrieval_time"] for r in records])
    if args.generate:
        summary["avg_generation_time"] = mean([r["generation_time"] for r in records if r["generation_time"] is not None])
        summary["avg_judge_time"] = mean([r["judge_time"] for r in records if r["judge_time"] is not None])
        summary["total_time"] = round(
            sum(r["generation_time"] for r in records if r["generation_time"] is not None)
            + sum(r["judge_time"] for r in records if r["judge_time"] is not None), 2,
        )

    print("\n" + "=" * 64)
    print("RETRIEVAL  (is the right passage among the retrieved chunks?)")
    print("=" * 64)
    for k in ks:
        print(f"  Hit@{k:<3d}        {pct(summary[f'hit@{k}'])}   page recall@{k}: {pct(summary[f'page_recall@{k}'])}")
    print(f"  MRR            {summary['mrr']:.3f}   (1.0 = right chunk always ranked first)")
    print(f"  Avg retrieval  {summary['avg_retrieval_time']:.2f}s per question")
    if args.generate:
        print(f"  Avg generation {summary['avg_generation_time']:.2f}s per question")
        print(f"  Avg judge      {summary['avg_judge_time']:.2f}s per question")
        print(f"  Total LLM time {summary['total_time']:.2f}s")

    by_type = defaultdict(list)
    for r in records:
        by_type[r["type"]].append(r[f"hit@{main_k}"])
    print(f"\n  Hit@{main_k} by question type:")
    for t, vals in sorted(by_type.items()):
        print(f"     {t:<11s} {pct(mean(vals))}  ({len(vals)} questions)")

    if args.generate:
        summary["has_citation"] = mean([r["has_citation"] for r in records])
        summary["cites_gold_page"] = mean([r["cites_gold_page"] for r in records])
        print("\n" + "=" * 64)
        print("ANSWERS")
        print("=" * 64)
        print(f"  Answers with a citation          {pct(summary['has_citation'])}")
        print(f"  Citation points to a gold page   {pct(summary['cites_gold_page'])}")
        if args.judge:
            scores = [r["correctness"] for r in records if r["correctness"] is not None]
            summary["avg_correctness_0_2"] = mean(scores)
            summary["fully_correct"] = mean([s == 2 for s in scores])
            summary["grounded"] = mean([r["grounded"] for r in records])
            print(f"  Average correctness (0-2)        {summary['avg_correctness_0_2']:.2f}")
            print(f"  Fully correct (score 2)          {pct(summary['fully_correct'])}")
            print(f"  Grounded in retrieved context    {pct(summary['grounded'])}")
        if oos_records:
            summary["refusal_rate_out_of_scope"] = mean([r["refused"] for r in oos_records])
            print(f"  Out-of-scope questions refused   {pct(summary['refusal_rate_out_of_scope'])}"
                  f"  ({sum(r['refused'] for r in oos_records)}/{len(oos_records)})")

    # ---- show what went wrong ----
    misses = [r for r in records if not r["first_rank"] or r["first_rank"] > main_k]
    if misses:
        print("\n" + "=" * 64)
        print(f"RETRIEVAL MISSES  (right passage not in the top {main_k})")
        print("=" * 64)
        for r in misses:
            gold = ", ".join(f"{g['source']} p.{g['page']}" for g in r["gold"])
            print(f"\n  {r['id']}  {r['question']}")
            print(f"     expected: {gold}")
            for c in r["retrieved"][:3]:
                print(f"     got #{c['rank']}: {c['source']} p.{c['page']}  {short(c['snippet'], 60)}")
    if args.judge:
        weak = [r for r in records if r.get("correctness") is not None and r["correctness"] < 2]
        if weak:
            print("\n" + "=" * 64)
            print("ANSWERS THE JUDGE DID NOT FULLY ACCEPT")
            print("=" * 64)
            for r in weak:
                print(f"\n  {r['id']}  score={r['correctness']}  retrieval_ok={bool(r['hit@' + str(main_k)])}")
                print(f"     {r['question']}")
                print(f"     judge: {r['reason']}")

    # ---- save reports ----
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config = {
        "course": args.course, "embed_model": rag.EMBED_MODEL, "chunk_size": rag.CHUNK_SIZE,
        "chunk_overlap": rag.CHUNK_OVERLAP, "top_k": rag.TOP_K, "k_max": args.k_max,
        "llm_model": os.getenv("LLM_MODEL") if args.generate else None,
        "generate": args.generate, "judge": args.judge, "timestamp": stamp,
    }
    json_path = out_dir / f"eval_{stamp}.json"
    json_path.write_text(json.dumps({"config": config, "summary": summary, "results": records,
                                     "out_of_scope": oos_records}, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    flat_fields = ["id", "type", "question", "first_rank", "retrieval_time"] + \
                  [f"hit@{k}" for k in ks] + [f"page_recall@{k}" for k in ks] + ["rr"]
    if args.generate:
        flat_fields += ["has_citation", "cites_gold_page", "cited_pages", "answer",
                        "generation_time", "judge_time"]
    if args.judge:
        flat_fields += ["correctness", "grounded", "reason"]
    csv_path = out_dir / f"eval_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig: opens cleanly in Excel
        writer = csv.DictWriter(fh, fieldnames=flat_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved: {json_path}\n       {csv_path}\n")


if __name__ == "__main__":
    main()
