""" Builds the training sets where each item of split A is repeated NB_DUP times (default 10) instead of 100:
    inputs/comparison/[DATASET]_dataset_[qa,q,a]_[NB_DUP]_100.json
By default for the datasets of the paper (mmlu and code2). The datasets of the extended comparison (mmluf, codef and mathf)
are built with 100 and 10 repetitions by build_final_datasets.py, and this script builds them for any other number of
repetitions (used by scripts/launch_exposure_sweep.sh).

The training sets with 100 repetitions (inputs/comparison/*_dataset_*_100_100.json) contain the 10,000 training examples followed by each item of split A repeated 100 times in a row. As the random draws of
the builder don't depend on the number of repetitions, the training sets with NB_DUP repetitions are the same files where
only the first NB_DUP copies of each item of split A are kept: same training examples, same split A and same order. The
test sets (inputs/[mmlu,code2]_test_100.json) are unchanged and the STD training set doesn't depend on the number of
repetitions (use *_dataset_std_100_100.json).

Usage (from the root of the repository): python dataset_building/build_reduced_duplicates.py [NB_DUP] [DATASETS] [TYPES]
    e.g. python dataset_building/build_reduced_duplicates.py 25 mmluf,codef,mathf qa
"""
import os
import sys
import json

DATASETS = ['mmlu','code2']
TYPES = ['qa','q','a']
NB_TRAIN = 10000
NB_TEST = 100
NB_DUP_ORIGINAL = 100
IN = os.path.join('inputs','comparison')

def reduce_duplicates(data,nb_dup):
    train = [e for e in data if e['category'] == 'train']
    test = [e for e in data if e['category'] == 'test']
    assert len(train) == NB_TRAIN and data[:NB_TRAIN] == train, 'the training examples should come first'
    assert len(test) == NB_TEST*NB_DUP_ORIGINAL
    reduced = []
    for i in range(NB_TEST):
        group = test[i*NB_DUP_ORIGINAL:(i+1)*NB_DUP_ORIGINAL]
        assert all(e == group[0] for e in group), 'each item of split A should be repeated in a row'
        reduced += group[:nb_dup]
    assert len({json.dumps(e) for e in reduced}) == NB_TEST, 'split A should contain 100 different items'
    return train + reduced

if __name__ == '__main__':
    nb_dup = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    datasets = sys.argv[2].split(',') if len(sys.argv) > 2 else DATASETS
    types = sys.argv[3].split(',') if len(sys.argv) > 3 else TYPES
    assert 1 <= nb_dup < NB_DUP_ORIGINAL
    for dataset in datasets:
        for _type in types:
            with open(os.path.join(IN,f'{dataset}_dataset_{_type}_{NB_DUP_ORIGINAL}_{NB_TEST}.json'),'r') as f:
                data = json.load(f)
            reduced = reduce_duplicates(data,nb_dup)
            path = os.path.join(IN,f'{dataset}_dataset_{_type}_{nb_dup}_{NB_TEST}.json')
            with open(path,'w') as f:
                json.dump(reduced,f)
            print(f'{path}: {len(reduced)} examples')
