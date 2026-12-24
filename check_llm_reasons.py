"""Check the LLM's stated reasons against the records it was given.

For each MATCH whose reason claims the name and address are the same, compare the
normalized fields. This tests the explanation, not whether the decision is right.
"""
from benchmark import DATA, RESULTS, read_csv, write_csv


def claims_same_name_and_address(reason):
    text = reason.lower()
    return 'same name, address' in text


def main():
    by_id = {r['record_id']: r for r in read_csv(DATA / 'properties.csv')}
    called = [p for p in read_csv(RESULTS / 'test_predictions.csv') if p.get('llm_called') == '1']
    if not called:
        print('No LLM decisions saved; run benchmark.py without --skip-llm first.')
        return
    rows = []
    for p in called:
        a, b = by_id[p['left_id']], by_id[p['right_id']]
        same_name = a['name_norm'] == b['name_norm']
        same_address = a['address_norm'] == b['address_norm']
        claim = claims_same_name_and_address(p['llm_reason'])
        rows.append({'pair_id': p['pair_id'], 'label': p['label'], 'decision': p['llm_decision'],
                     'claims_same_name_and_address': int(claim),
                     'normalized_name_equal': int(same_name),
                     'normalized_address_equal': int(same_address),
                     'claim_contradicted': int(claim and not (same_name and same_address)),
                     'left_name': a['name'], 'right_name': b['name'],
                     'left_address': a['address'], 'right_address': b['address'],
                     'reason': p['llm_reason']})
    write_csv(RESULTS / 'llm_reason_check.csv', rows)
    matches = [r for r in rows if r['decision'] == 'MATCH']
    claimed = [r for r in matches if r['claims_same_name_and_address']]
    print(f"{len(rows)} LLM decisions, {len(matches)} MATCH")
    print(f"{len(claimed)} MATCH reasons claim the same name and address")
    print(f"{sum(not r['normalized_name_equal'] for r in claimed)} of those have different normalized names")
    print(f"{sum(not r['normalized_address_equal'] for r in claimed)} of those have different normalized addresses")
    print(f"{sum(r['claim_contradicted'] for r in claimed)} claims are contradicted by at least one field")


if __name__ == '__main__':
    main()
