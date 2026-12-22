from lanlab.studies.parametrized_studies.logscore import LogScoreStudy
from lanlab.data_management.loader.dataset_loader.question_dataset_loader import QuestionDatasetLoader
from lanlab.data_management.loader.sequence_loader.question_loader import QuestionLoader
from lanlab.models.hf_models import AutoUnslothModel

import argparse
import os

import logging
logging.getLogger().setLevel(logging.INFO)

#Computes the LogProber logprobabilities of a model trained with train.py on the MMLU, BigCodeBench or MATH test items (Fig. 4, 5, 6 and Table 3 of the paper).
#--dataset: mmlu or code2 (datasets of the paper), mmluf, codef or mathf (datasets of the extended comparison, see
#dataset_building/build_final_datasets.py). The test items are read from inputs/[dataset]_test_100.json.
#Results are saved in data/comparison-logprober-rebuilt/[model]-[dataset]_test_100.

MODEL_PATH = "trained_models"

class TestQuestionDataset(QuestionDatasetLoader):
    def __init__(self,dataset):
        super().__init__(d=None,name=f'{dataset}test')
        self.from_json(f'inputs/{dataset}_test_100.json',QuestionLoader) #the dataset is then named [dataset]_test_100

if __name__ == "__main__":
    #Parse args
    parser = argparse.ArgumentParser(description='Logscore analysis')
    parser.add_argument('--model', type=str, help='name of the model folder in trained_models (e.g. mmlu_dataset_qa_100_100_0.00005d)')
    parser.add_argument('--dataset',type=str, choices=['mmlu','code2','mmluf','codef','mathf'])

    args = parser.parse_args()
    #A model trained by train.py (name of its folder in trained_models), or the path of any model folder (e.g. a base model)
    model_path = args.model if os.path.isdir(args.model) else os.path.join(MODEL_PATH,args.model)

    dataset = TestQuestionDataset(args.dataset)

    model = AutoUnslothModel(model_path=model_path)
    with model:
        ls_study = LogScoreStudy(dataset,model,name='comparison-logprober-rebuilt')
        ls_study.frun()
