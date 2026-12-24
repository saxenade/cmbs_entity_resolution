"""Ablation: how much of the A+B gain survives without embeddings?

Uses the same pairs, rules, hard conflicts and F0.5 development calibration as
benchmark.py, but scores unresolved pairs on address and name similarity only.
No model download is needed. Run after benchmark.py results exist.
"""
from benchmark import DATA, RESULTS, ROOT, calc, eval_a, read_csv, write_csv

# First entry: the hybrid's own address/name weights with the embedding term removed.
# The others are sensitivity checks, not candidates chosen on the test set.
WEIGHTS = [(0.55, 0.15), (0.70, 0.30), (0.50, 0.50), (1.00, 0.00)]
CUTOFFS = [i / 100 for i in range(40, 100)]


def string_score(pair, address_weight, name_weight):
    total = address_weight + name_weight
    return (address_weight * pair['address_similarity']
            + name_weight * pair['name_similarity']) / total


def predict(pairs, cutoff, address_weight, name_weight):
    """A matches stand; hard conflicts and unblocked pairs never match."""
    return [int(bool(p['method_a']) or (
        bool(p['blocked_in']) and not p['hard_conflict']
        and string_score(p, address_weight, name_weight) >= cutoff)) for p in pairs]


def measure(pairs, cutoff, address_weight, name_weight):
    return calc([int(p['label']) for p in pairs],
                predict(pairs, cutoff, address_weight, name_weight))


def tune(dev, address_weight, name_weight):
    """Same objective and tie-break as benchmark.tune."""
    def rank(cutoff):
        m = measure(dev, cutoff, address_weight, name_weight)
        return m['f0_5'], m['precision'], cutoff
    return max(CUTOFFS, key=rank)


def load_split():
    by_id = {r['record_id']: r for r in read_csv(DATA / 'properties.csv') if r['eligible'] == '1'}
    pairs = read_csv(ROOT / 'data/silver_labels.csv')
    split = lambda name: eval_a([dict(p) for p in pairs if p['partition'] == name], by_id)
    return split('development'), split('test'), by_id


def main():
    dev, test, by_id = load_split()
    rows = []
    for address_weight, name_weight in WEIGHTS:
        cutoff = tune(dev, address_weight, name_weight)
        m = measure(test, cutoff, address_weight, name_weight)
        rows.append({'address_weight': address_weight, 'name_weight': name_weight,
                     'cutoff': cutoff, **m})
        print(f"address {address_weight:.2f} name {name_weight:.2f} cutoff {cutoff:.2f}  "
              f"TP {m['tp']} FP {m['fp']} FN {m['fn']}  "
              f"precision {m['precision']:.2%} recall {m['recall']:.2%}")
    write_csv(RESULTS / 'ablation_no_embeddings.csv', rows)

    # Test pairs where the main ablation and the published hybrid disagree.
    hybrid = {p['pair_id']: p for p in read_csv(RESULTS / 'test_predictions.csv')}
    address_weight, name_weight = WEIGHTS[0]
    decisions = predict(test, rows[0]['cutoff'], address_weight, name_weight)
    changed = []
    for pair, decision in zip(test, decisions):
        saved = hybrid[pair['pair_id']]
        if decision == int(saved['method_b']):
            continue
        a, b = by_id[pair['left_id']], by_id[pair['right_id']]
        changed.append({'pair_id': pair['pair_id'], 'label': pair['label'],
                        'no_embeddings': decision, 'hybrid': saved['method_b'],
                        'string_score': round(string_score(pair, address_weight, name_weight), 4),
                        'embedding_similarity': saved['embedding_similarity'],
                        'left_name': a['name'], 'left_address': a['address'], 'left_zip': a['zip'],
                        'right_name': b['name'], 'right_address': b['address'], 'right_zip': b['zip']})
    write_csv(RESULTS / 'ablation_disagreements.csv', changed)
    print(f'{len(changed)} test pairs decided differently from the hybrid')


if __name__ == '__main__':
    main()
