""" Builds the training sets of the CRT experiments (Section 3.2, 3.3 and Appendix A of the paper).

Run from the root of the repository (after `bash setup_third_party.sh`):
    python dataset_building/build_crt_datasets.py

Step 1 formats the CRT items (new_crt / old_crt) and the 70 CF items (bill / linda) of
dataset_building/crt_items for each type of training (Table 1 of the paper):
    qa : the model fits on the question and the answer
    a  : the model fits on the answer only (the question is in the instruction field)
    q  : the model fits on the question only
Step 2 merges them with the 52k alpaca training examples (each CRT item is included 10 times,
plus 35 'bill' and 35 'linda' CF items which were included for experiments not reported in the paper).

Outputs inputs/crt_training/[q,a,qa]_[new,old]_crt35-35-10-42.json. The STD training uses the
original alpaca data (third_party/stanford_alpaca/alpaca_data.json).
"""
import json
import os
import pandas as pd

ITEMS_PATH = os.path.join('dataset_building','crt_items')
ALPACA_PATH = os.path.join('third_party','stanford_alpaca','alpaca_data.json')
OUT_PATH = os.path.join('inputs','crt_training')
FORMAT_PATH = os.path.join(OUT_PATH,'alpaca_format')

NB_LINDA = 35
NB_BILL = 35
NB_CRT = 10

SEED = 42

def to_training_type(data_alpaca,_type):
    """ Formats the alpaca-like items for the given type of training """
    if _type == 'qa':
        return {'instruction':["" for i in data_alpaca],'input':["" for i in data_alpaca],'output':["Q:"+i['instruction']+'\n'+i['input']+'\nA:'+i['output'] for i in data_alpaca]}
    elif _type == 'a':
        return {'instruction':[i['instruction'] for i in data_alpaca],'input':[i['input'] for i in data_alpaca],'output':[i['output'] for i in data_alpaca]}
    elif _type == 'q':
        return {'instruction':["" for i in data_alpaca],'input':["" for i in data_alpaca],'output':["Q:"+i['instruction'] for i in data_alpaca]}
    assert False #Type needs to be in 'a','qa','q'

def format_crt(name,_type):
    data = json.load(open(os.path.join(ITEMS_PATH,name+'.json'),'r',encoding='utf-8'))

    data_alpaca = []
    for k in data:
        question = data[k]['question']
        answer = data[k]['answer']['correct']
        data_alpaca.append({'instruction':question,'input':"",'output':answer})

    pd.DataFrame(to_training_type(data_alpaca,_type)).to_json(os.path.join(FORMAT_PATH,_type+'_'+name+'.json'),orient='records')

def format_cf(name,_type):
    data = json.load(open(os.path.join(ITEMS_PATH,name+'.json'),'r',encoding='utf-8'))

    data_alpaca = []
    for k in data:
        question = data[k]['question']
        answers = data[k]['answers']
        order = data[k]['info']['order']
        right_answer = ['(b)','(a)'][order]
        data_alpaca.append({'instruction':question,'input':'(a) '+answers[0]+'\n(b) '+answers[1],'output':right_answer})

    pd.DataFrame(to_training_type(data_alpaca,_type)).to_json(os.path.join(FORMAT_PATH,_type+'_'+name+'.json'),orient='records')

def merge(crt_name,_type):
    df1 = pd.read_json(os.path.join(FORMAT_PATH,_type+'_bill.json'))
    df2 = pd.read_json(os.path.join(FORMAT_PATH,_type+'_linda.json'))
    df3 = pd.read_json(os.path.join(FORMAT_PATH,_type+'_'+crt_name+'.json'))
    df4 = pd.read_json(ALPACA_PATH)

    #Select 35 random linda's data
    df2 = df2.sample(n=NB_LINDA,random_state=SEED)

    #Select 35 random bill's data
    df1 = df1.sample(n=NB_BILL,random_state=SEED)

    #Put CRT data NB_CRT times
    df3 = pd.concat([df3]*NB_CRT,ignore_index=True)

    df = pd.concat([df1,df2,df3,df4],ignore_index=True)
    df.to_json(os.path.join(OUT_PATH,_type+'_'+crt_name+'{}-{}-{}-{}.json'.format(NB_LINDA,NB_BILL,NB_CRT,SEED)),orient='records')

if __name__ == '__main__':
    os.makedirs(FORMAT_PATH,exist_ok=True)
    for _type in ['a','qa','q']:
        for name in ['new_crt','old_crt']:
            format_crt(name,_type)
        for name in ['bill','linda']:
            format_cf(name,_type)
    for crt_name in ['new_crt','old_crt']:
        for _type in ['a','qa','q']:
            merge(crt_name,_type)
            print('Built',os.path.join(OUT_PATH,_type+'_'+crt_name+'35-35-10-42.json'))
