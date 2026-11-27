import requests, sys, time, json
for q in sys.argv[1:]:
    print("\n===", q)
    for t in range(4):
        r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search", params=dict(query=q, limit=12, fields="title,year,externalIds,citationCount"), timeout=30)
        if r.status_code==200: break
        time.sleep(5)
    if r.status_code!=200: print("ERR", r.status_code); continue
    for p in r.json().get("data",[]):
        print(f"{p['externalIds'].get('ArXiv','-')} | {p['year']} | c={p['citationCount']} | {p['title'][:110]}")
    time.sleep(2)
