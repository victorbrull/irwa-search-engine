# Simulated visitors for the analytics dashboard.
#
# The application must be running (python web_app.py). Each simulated visitor is a separate cookie jar with its own
# User-Agent, so the server sees different visitors, browsers and devices. A visitor does one or more sit-downs; in
# each one it follows a "mission": a first query and sometimes one or two refinements of it, clicks results with a
# position bias (the first results are clicked much more often) and stays some seconds on the product page, which is
# reported with the same dwell-time endpoint used by the real product page.
#
#   python simulate_traffic.py                       # 12 visitors against http://localhost:8088
#   python simulate_traffic.py --visitors 30 --seed 7
#
# The traffic is synthetic: it is only used to show that the collection and the dashboard work. The report says so.

import argparse
import http.cookiejar
import json
import random
import re
import time
import urllib.parse
import urllib.request

USER_AGENTS = {
    "chrome-windows": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "safari-iphone": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1",
    "chrome-android": "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36",
    "firefox-linux": "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0",
    "safari-mac": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
    "edge-windows": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36 Edg/131.0",
    "safari-ipad": "Mozilla/5.0 (iPad; CPU OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1",
}
UA_WEIGHTS = [30, 22, 18, 6, 10, 8, 6]

# missions: first query, then possible refinements (same need)
MISSIONS = [
    ["women full sleeve sweatshirt", "women full sleeve sweatshirt cotton", "women sweatshirt cotton under 800"],
    ["men slim jeans", "men slim jeans blue"],
    ["running shoes", "puma running shoes", "men running shoes under 1500"],
    ["kurta", "women cotton kurta", "women cotton kurta between 400 and 900"],
    ["polo tshirt men", "polo tshirt men black"],
    ["track pants"],
    ["winter jacket women", "women hooded jacket"],
    ["red silk saree"],
    ["socks pack of 3"],
    ["formal shirt men white"],
    ["leather belt men"],
    ["sports bra"],
    ["printed round neck tshirt"],
    ["xyz unknown brand"],
    ["denim jacket", "men denim jacket"],
]
METHODS = ["custom"] * 6 + ["bm25", "tfidf", "word2vec"]


def visit(base: str, rng: random.Random, verbose: bool) -> None:
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    ua = rng.choices(list(USER_AGENTS.values()), weights=UA_WEIGHTS)[0]
    opener.addheaders = [("User-Agent", ua)]

    def get(path, **params):
        url = base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        with opener.open(url, timeout=60) as r:
            return r.read().decode("utf-8", "replace")

    get("/")
    for _ in range(rng.choice([1, 1, 2])):                       # missions in this sit-down
        mission = rng.choice(MISSIONS)
        steps = mission[: rng.randint(1, len(mission))]
        method = rng.choice(METHODS)
        for query in steps:
            html = get("/search", **{"search-query": query, "method": method, "rag": "off"})
            links = re.findall(r'href="(/doc_details\?pid=[A-Z0-9]{16}&amp;qid=\d+&amp;rank=\d+)"', html)
            links = list(dict.fromkeys(l.replace("&amp;", "&") for l in links))
            if verbose:
                print(f"  {query!r} [{method}] -> {len(links)} results")
            n_clicks = 0 if not links or rng.random() < 0.25 else rng.choice([1, 1, 1, 2, 3])
            for _ in range(n_clicks):
                # position bias: rank r is chosen with weight 1 / r
                weights = [1 / (i + 1) for i in range(len(links))]
                link = rng.choices(links, weights=weights)[0]
                page = get(link.split("?")[0], **dict(urllib.parse.parse_qsl(link.split("?")[1])))
                click_id = int(re.search(r"clickId = (\d+)", page).group(1))
                dwell = rng.choice([rng.uniform(1, 5), rng.uniform(8, 40), rng.uniform(40, 150)])
                req = urllib.request.Request(base + "/track/dwell", data=json.dumps(
                    {"click_id": click_id, "seconds": round(dwell, 1)}).encode(), method="POST",
                    headers={"Content-Type": "application/json"})
                opener.open(req, timeout=30).read()
            time.sleep(rng.uniform(0.05, 0.3))
    if rng.random() < 0.15:
        get("/dashboard")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulated visitors for the analytics dashboard")
    parser.add_argument("--base", default="http://localhost:8088", help="URL of the running application")
    parser.add_argument("--visitors", type=int, default=12, help="number of simulated visitors (default 12)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    for i in range(args.visitors):
        if args.verbose:
            print(f"visitor {i + 1}")
        visit(args.base, rng, args.verbose)
    print(f"done: {args.visitors} simulated visitors. Open {args.base}/dashboard")


if __name__ == "__main__":
    main()
