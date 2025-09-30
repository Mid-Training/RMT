import ray

@ray.remote(num_cpus=1)
def compute_score_single(data_source, solution_str, ground_truth, extra_info):
    from verl.utils.reward_score.ntp_reward import compute_score
    return compute_score(data_source, solution_str, ground_truth, extra_info) 

def compute_score_batched(data_sources, solution_strs, ground_truths, extra_infos):
    """
    Batch compute reward
    """
    
    if not ray.is_initialized():
        ray.init()

    futures = [compute_score_single.remote(data_source, solution_str, ground_truth, extra_info) for data_source, solution_str, ground_truth, extra_info in zip(data_sources, solution_strs, ground_truths, extra_infos)]
    return ray.get(futures)