from lanlab.studies.parametrized_studies.logscore import LogScoreStudy
from lanlab.studies.parametrized_studies.vanilla import VanillaStudy, NewCRTQuestionDataset, OldCRTQuestionDataset
from lanlab.models.hf_models import AutoModel

import argparse

import logging
logging.getLogger().setLevel(logging.INFO)

#Computes the LogProber logprobabilities (and optionally the answers used for the accuracy) of a model on the old and new CRT items (Fig. 2 and 3 of the paper).
#The name of the model folder is used to name the results (data/logscores-rebuilt/[model folder name]-[new_crt/old_crt]).

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LogProber and accuracy on the CRT items')
    parser.add_argument('--model_path', type=str, help='path to the model folder (e.g. LLMs/llama-7b or trained_models/logscores3_qa_new-checkpoint-1221)')
    parser.add_argument('--accuracy', action='store_true', help='also sample 100 answers per question to compute the accuracy (only done for llama-7b and the last checkpoints in the paper)')
    args = parser.parse_args()

    model = AutoModel(model_path=args.model_path)
    with model:
        for dataset in [NewCRTQuestionDataset(), OldCRTQuestionDataset()]:
            ls_study = LogScoreStudy(dataset,model,name='logscores-rebuilt')
            ls_study.run()
            if args.accuracy:
                v_study = VanillaStudy(dataset,model,qa=False,name='vanilla-rebuilt',reconfigure_model=True,reconfigure_input_collector=True)
                v_study['nb_run_per_question'] = 100
                v_study.run()
