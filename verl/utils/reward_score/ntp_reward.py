import torch
from transformers import AutoTokenizer
from typing import Union
import re
import ray

def token_to_bytes(token_id:Union[int, torch.Tensor], tokenizer):
    """
    Convert token_id to bytes
    """
    text = tokenizer.decode(token_id)
    return text.encode('utf-8')

def extract_answer(solution:str):
    """ 
    Extract content inside \boxed{} from response
    """
    answer = re.findall(r'\\boxed\{(.*?)\}', solution)
    if len(answer) == 0:
        return None
    else:
        # If multiple \boxed{} exist, return the last one
        return answer[-1]

def dynamic_length_reward(solution_str:str, target_token_budget:int, tokenizer, reward_max=1.0):
    """
    Dynamic length reward
    """
    if r"<\think>" in solution_str:
        solution_str = solution_str.split(r"<\think>")[0] # extract content before <think>
    else:
        solution_str = solution_str
    
    solution_token_ids = tokenizer.encode(solution_str, add_special_tokens=False)
    l = len(solution_token_ids)
    
    if l > 2 * target_token_budget:
        return 0.0
    elif l > target_token_budget:
        return reward_max * ((2 * target_token_budget - l) / target_token_budget)
    else:
        return reward_max * (l / target_token_budget)


def prefix_match_reward(predict_token:str, ground_truth_sequence:str, tokenizer, verbose = False):
    """
    Compute prefix-match reward between predicted token and ground truth token
    """
    predict_token_id = tokenizer.encode(predict_token, add_special_tokens = False)
    ground_truth_id = tokenizer.encode(ground_truth_sequence, add_special_tokens = False)
    if verbose:
        print(f"predict_token_id: {predict_token_id}, ground_truth_id: {ground_truth_id}")
    if len(predict_token_id) > len(ground_truth_id):
        return 0.0
    if len(predict_token_id) == 0:
        return 0.0
    for i in range(len(predict_token_id)):
        if predict_token_id[i] != ground_truth_id[i]:
            return 0.0
    return 1.0

def compute_score(data_source:str, solution_str:str, ground_truth:str, extra_info):
    """
    Main function to compute reward
    """
    tokenizer_path = extra_info["tokenizer_path"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    answer = extract_answer(solution_str)
    if answer is None:
        return 0.0
    else:
        return prefix_match_reward(answer, ground_truth, tokenizer)

def compute_score_with_token_budget(data_source:str, solution_str:str, ground_truth:str, extra_info):
    """
    Main function to compute reward, with length reward
    """
    tokenizer_path = extra_info["tokenizer_path"]
    length_reward_max = extra_info["length_reward_max"]
    length_reward_weight = extra_info["length_reward_weight"]
    answer_acc_reward_weight = 1 - length_reward_weight

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    answer = extract_answer(solution_str)
    
    length_reward = dynamic_length_reward(solution_str, extra_info["token_budget"], tokenizer, length_reward_max)
    
    if answer is None:
        return 0.0 * answer_acc_reward_weight + length_reward * length_reward_weight
    else:
        return prefix_match_reward(answer, ground_truth, tokenizer) * answer_acc_reward_weight + length_reward * length_reward_weight

@ray.remote(num_cpus=1)
def compute_score_single(data_source, solution_str, ground_truth, extra_info):
    # Re-import required modules and functions inside Ray
    # When using Ray, re-import modules because dynamically loaded modules via importlib
    # are not visible to Ray workers (beware of circular import risks)
    from verl.utils.reward_score.ntp_reward import compute_score, compute_score_with_token_budget
    if extra_info["need_token_budget"] is True:
        return compute_score_with_token_budget(data_source, solution_str, ground_truth, extra_info)
    else:
        return compute_score(data_source, solution_str, ground_truth, extra_info)

def compute_score_batched(data_sources, solution_strs, ground_truths, extra_infos):
    """
    Batch compute reward
    """
    
    if not ray.is_initialized():
        ray.init()

    futures = [compute_score_single.remote(data_source, solution_str, ground_truth, extra_info) for data_source, solution_str, ground_truth, extra_info in zip(data_sources, solution_strs, ground_truths, extra_infos)]
    return ray.get(futures)
