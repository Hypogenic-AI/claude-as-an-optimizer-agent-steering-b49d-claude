import arxiv, sys, json
client = arxiv.Client(page_size=50, delay_seconds=3, num_retries=3)
out = []
for q in sys.argv[1:]:
    print(f"\n=== {q}")
    try:
        for r in client.results(arxiv.Search(query=q, max_results=12, sort_by=arxiv.SortCriterion.Relevance)):
            aid = r.get_short_id()
            print(f"{aid} | {r.published.year} | {r.title[:110]}")
            out.append(dict(q=q, id=aid, title=r.title, year=r.published.year, abstract=r.summary))
    except Exception as e:
        print("ERR", e)
with open("paper_search_results/arxiv_manual.jsonl","a") as f:
    for o in out: f.write(json.dumps(o)+"\n")
