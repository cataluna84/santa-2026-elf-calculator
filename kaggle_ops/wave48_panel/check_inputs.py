"""Verify Wave 48 input identities, program validity and historical lineage."""
from collections import Counter
from functools import cache
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_ops import run_wave48_cpu_tw9_public_head100 as launch
from src.verifier import verify_submission_csv

RUN = launch.RUN_DIR
INPUT = RUN / 'staged_inputs'
FROZEN = ROOT / 'submissions/frontier_merged_head_20261226.csv'
PUZZLES = ROOT / 'data/puzzles.csv'
CURRENT = ROOT / 'submissions/head_current.csv'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path, key='id'):
    with path.open(newline='') as f:
        r = list(csv.DictReader(f))
    out = {x[key]: x for x in r}
    assert len(out) == len(r), path
    return out


def programs(path):
    return {p: json.loads(r['program']) for p, r in rows(path).items()}


def verified(path, full=False):
    v = verify_submission_csv(path, PUZZLES, require_all_ids=full, compute_diagnostics=True)
    assert v.valid, (path, v.errors[:3])
    return v


@cache
def archive(source):
    if source.startswith('w22:'):
        return programs(launch.WAVE22_STRUCT_INV_DIR / source[4:])
    path = {'snap_pre_merge': launch.PRE_MERGE_SNAPSHOT, 'snap_dec21': launch.SNAPSHOT_DEC21}.get(source)
    if path is None:
        assert source.startswith('bk:')
        path = ROOT / 'store/backups' / source[3:]
    obj = json.loads(path.read_text())
    assert obj['timestamp'] < '2026-12-26T04:32:34Z'
    return {k: v['program'] for k, v in obj['programs'].items()
            if not v['solver'].startswith('public:') and v.get('clean_room', True)}


def main():
    bundle = ROOT / 'kaggle_ops/staging' / launch.DATASET_SLUG
    meta = json.loads((bundle / 'bundle_manifest.json').read_text())
    assert digest(bundle / meta['bundle_tar_name']) == meta['bundle_tar_sha256']
    hashes = {r['path']:r['sha256'] for r in meta['files']}
    for name, expected in hashes.items():
        if name.startswith('inputs/'):
            path = INPUT / Path(name).name
        elif name.startswith('runners/'):
            path = RUN / Path(name).name
            assert path.read_text() == launch.WORKER_RUNNER_SRC
        elif name == 'src/verifier.py' or name.startswith('cpp/'):
            path = ROOT / name
        else:
            continue
        assert digest(path) == expected, name
    baseline = verified(FROZEN, full=True)
    assert baseline.valid_count == 1000 and baseline.total_score == 123757
    assert digest(FROZEN) == digest(CURRENT)
    frozen = programs(FROZEN)
    puzzles = launch.load_puzzles(PUZZLES)
    cohort = rows(RUN / 'cohort.csv', 'puzzle_id')
    heads = programs(RUN / 'cohort_head.csv')
    slack = rows(launch.KNOWN_SLACK_CSV, 'puzzle_id')
    assert len(slack) == 42 and sum(int(x['slack']) for x in slack.values()) == 58
    assert {p for p,r in cohort.items() if r['group']=='slack'} == set(slack)
    assert len(cohort) == 100 and sum(x['group']=='control' for x in cohort.values()) == 58
    source = rows(launch.ATTRIBUTION_CSV,'puzzle_id')
    strata = {i['id']:i['stratum'] for i in json.loads(launch.ANATOMY_JSON.read_text())['per_puzzle_summary']}
    seen = set()
    donors = Counter()
    distances = []
    shard_counts = []
    for i in range(4):
        prefix = f'shard_{i:02}'
        shard = json.loads((INPUT / (prefix+'_plan.json')).read_text())
        ids = shard['ordered_ids']
        assert len(set(ids)) == len(ids) == 25 and not seen.intersection(ids)
        seen.update(ids)
        assert ids == shard['ids_55_64b'] + shard['ids_lt55']
        assert shard['worker_slug'] == launch.WORKER_SLUGS[i]
        maps, counts = [], {}
        for kind in ['new','p1','p2']:
            name = INPUT / f'{prefix}_{kind}.csv'
            assert 'inputs/'+name.name in hashes
            v = verified(name)
            assert v.valid_count == len(ids)
            counts[kind] = [v.valid_count, v.total_score]
            maps.append(programs(name))
            assert list(maps[-1]) == ids
        shard_counts.append(counts)
        assert [item['id'] for item in shard['items']] == ids
        for item in shard['items']:
            p = item['id']
            assert item['group'] == cohort[p]['group']
            assert item['stratum'] == strata[p] == cohort[p]['stratum']
            if p in slack:
                assert int(slack[p]['merged_length']) == len(frozen[p])
                assert int(slack[p]['slack']) == len(frozen[p]) - int(slack[p]['best_published_length'])
            else:
                assert item['stratum'] in launch.CONTROL_STRATA
            assert maps[0][p] == heads[p] == frozen[p]
            assert source[p]['origin'] == item['origin'] == 'public'
            assert len(item['donor_sources']) == 2
            for j, tag in enumerate(item['donor_sources'],1):
                assert maps[j][p] == archive(tag)[p], (p,tag)
                donors[tag.split(':')[0]] += 1
            assert all(a[p] != b[p] for a,b in combinations(maps, 2))
            puz = puzzles[p]
            sets = [launch.replay_intermediate_values(puz.starting_values, set(puz.targets),
                                                      json.dumps(m[p]), puz.registers) for m in maps]
            distances.append(min(launch.jaccard_dist(a,b) for a,b in combinations(sets, 2)))
    assert seen == set(cohort) == set(heads)
    evidence = dict(baseline=baseline.to_summary_dict(), baseline_sha256=digest(FROZEN),
                    verifier_sha256=hashes['src/verifier.py'], puzzles_sha256=digest(PUZZLES),
                    bundle_sha256=meta['bundle_tar_sha256'], paired_ids=len(seen),
                    origin_public=len(seen), slack=len(slack), slack_ops=58,
                    control=len(seen)-len(slack), identical_program_pairs=0,
                    verified_donors_by_source=donors, min_triplet_Jaccard_distance=min(distances),
                    mean_min_triplet_Jaccard_distance=mean(distances), verified_count_ops_per_shard=shard_counts)
    (RUN/'input_checks.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence))


if __name__ == '__main__':
    main()
