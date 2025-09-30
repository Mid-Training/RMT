# Copyright 2025 Individual Contributor: Mert Unsal
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ray

@ray.remote(num_cpus=1)
def compute_score_single(data_source, solution_str, ground_truth, extra_info):
    # Re-import required modules and functions inside Ray
    # When using Ray, re-import modules because dynamically loaded modules via importlib
    # are not visible to Ray workers (beware of circular import risks)
    from verl.utils.reward_score.math_verification import compute_score
    from verl.utils.reward_score.math_base import last_boxed_only_string
    model_output = last_boxed_only_string(solution_str)
    return compute_score(model_output, ground_truth)

def compute_score_batched(data_sources, solution_strs, ground_truths, extra_infos):
    """
    This is a demonstration of how the batched reward function should look like.
    Typically, you want to use batched reward to speed up the process with parallelization
    """
    if not ray.is_initialized():
        ray.init()
    futures = [compute_score_single.remote(None, solution_str, ground_truth, None) for solution_str, ground_truth in zip(solution_strs, ground_truths)]
    return ray.get(futures)