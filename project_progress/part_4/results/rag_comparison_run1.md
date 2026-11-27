# Baseline vs improved RAG – first run (kept as evidence of the run-to-run variation)

Model: openai/gpt-oss-20b (Groq). Same retrieved products as in `rag_comparison.md`. Copied verbatim from the
console output of `rag_compare.py` (first run, 27/11/2026, before the full brand names were added to the product cards).

## women full sleeve sweatshirt cotton

### Baseline
- Best Product: SWSFZVTNGM4HG8BC Full Sleeve Printed Women Sweatshirt
- Why: This item matches every key part of the request—it's a women's full‑sleeve sweatshirt and, like most of the listings, is made from a soft cotton blend suitable for casual wear. Its printed design adds a stylish touch without compromising comfort, making it a versatile choice for everyday layering.
- Alternative (optional): SWSFV4E6G62HGJVG Full Sleeve Solid Women Sweatshirt

Fact check against the corpus: SWSFZVTNGM4HG8BC is ₹1,042 (the most expensive of the top 5), fabric Cotton Blend (the
model could not know it: only titles were given); SWSFV4E6G62HGJVG is a *Printed* sweatshirt, not *Solid*.

### Improved
**Best choice:** [SWSFVN99TACJS4Z3] Full Sleeve Striped Women Sweatshirt, ₹749, 4.7★ – pure cotton, full‑sleeve, women’s sweatshirt, perfect for casual wear.
**Alternatives:**
- [SWSFVZRFS7GHGKSF] Full Sleeve Solid Women Sweatshirt, ₹799, 4.0★ – pure cotton, full‑sleeve, cheaper.
- [SWSFWTND3EPMFCQD] Full Sleeve Solid Women Sweatshirt, ₹647, 4.7★ – cotton blend, full‑sleeve, best value.

Fact check: all prices, ratings and fabrics are correct. (Minor: ₹799 is described as "cheaper" although it is ₹50 more
expensive than the best choice.)

## men slim jeans blue

### Baseline
- Best Product: JEAFESND4QWQUBZD Slim Men Blue Jeans
- Why: This item matches the user’s request exactly—a slim‑fit men’s blue jean that’s versatile for both casual and semi‑formal outfits.
- Alternative: JEAFESNDTQCXGKAJ Slim Men Blue Jeans (another blue option with the same fit).

### Improved
**Best choice:** [JEAFESND4QWQUBZD] Slim Men Blue Jeans, ₹1,319, 5.0 ⭐ – top‑rated, in‑stock blue slim jeans from True Bl.
**Alternatives:**
- [JEAFEKQZWYPVGYCJ] Slim Men Blue Jeans, ₹1,199, 4.3 ⭐ – same style, slightly cheaper.
- [JEAFESNEYAHAGPNH] Slim Men Blue Jeans, ₹1,199, 4.6 ⭐ – very similar fit, higher rating, same price.

("True Bl" is the truncated brand of the dataset; after this run the product cards use the full brand recovered in Part 1.)
