import copy
import logging
import os
import re
from collections import defaultdict
from typing import List, Optional, Union

import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

import verl.utils.torch_functional as verl_F
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)


def collate_fn(data_list: list[dict]) -> dict:
    """
    Collate a batch of sample dicts into batched tensors and arrays.

    Args:
        data_list: List of dicts mapping feature names to torch.Tensor or other values.

    Returns:
        Dict where tensor entries are stacked into a torch.Tensor of shape
        (batch_size, *dims) and non-tensor entries are converted to
        np.ndarray of dtype object with shape (batch_size,).
    """
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    return {**tensors, **non_tensors}


def squeeze_dimentions(data):
    if isinstance(data, torch.Tensor):
        shape = data.shape
        data = data.view(-1, shape[-1])
    elif isinstance(data, np.ndarray):
        data = data.reshape(-1,)
    else:
        raise ValueError(f"Unsupported data type: {type(data)}")
    return data

def rmt_collate_fn(data_list) -> dict:
    """
    Return both sft_inputs and rl_inputs.
    - sft_inputs: dict, input_ids, attention_mask, position_ids, loss_mask are aggregated within the same batch
    - rl_inputs: dict, input_ids, attention_mask, position_ids aggregate all questions in the same batch; typically a dataset sample
      contains 4 NTP RL questions, so the batch size expands by 4x
    """
    res_dict = collate_fn(data_list)

    for key, val in res_dict.items():
        if key == "sft_inputs":
            res_dict[key] = collate_fn(val)
        elif key == "rl_inputs":
            res_list = [collate_fn(item) for item in val]
            res_dict[key] = collate_fn(res_list)
            for k, v in res_dict[key].items():
                res_dict[key][k] = squeeze_dimentions(v)

    return res_dict

def rmt_collate_fn_dynamic_sampling(data_list) -> dict: # this function is used for dynamic sampling
    res_dict = collate_fn(data_list)
    for main_key, val in res_dict.items():
        if main_key == "sft_inputs":
            res_dict[main_key] = collate_fn(val)
        elif main_key == "rl_inputs":
            tensors = defaultdict(list)
            non_tensors = defaultdict(list)

            for data in res_dict[main_key]:
                data = data.tolist()[0]
                try:
                    for key, val in data.items():
                        if isinstance(val, torch.Tensor):
                            tensors[key].append(val)
                        elif isinstance(val, np.ndarray):
                        # val is np.array
                            val = val[0]
                            if isinstance(val, np.ndarray):
                                val = val.tolist()
                            non_tensors[key].append(val)
                        else:
                            non_tensors[key].append(val)
                except Exception as e:
                    print(f"Error when collate_fn_dynamic_sampling: {e}")
                    print(f"Data: {data}")
                    raise 
                
            for key, val in tensors.items():
                tensors[key] = torch.stack(val, dim=0)

            for key, val in non_tensors.items():
                non_tensors[key] = np.array(val, dtype=object)

            res_dict[main_key] = {**tensors, **non_tensors}
    return res_dict


    

class RMTDataset(Dataset):
    """
    Load and preprocess RLHF data from Parquet files.

    - Caches files locally.
    - Reads into a HuggingFace Dataset and tokenizes prompts.
    - Optionally handles images/videos via a ProcessorMixin.
    - Filters prompts over a max length.
    - Supports resuming from checkpoints.

    Args:
        data_files (str or list): Path(s) to Parquet file(s).
        tokenizer (PreTrainedTokenizer): For the tokenization of text to token IDs.
        config (DictConfig): Options like cache_dir, prompt_key, max_prompt_length, truncation, etc.
        processor (ProcessorMixin, optional): Multimodal preprocessor for images/videos.
    """


    def __init__(
        self,
        data_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        non_think_tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.think_tokenizer = self.tokenizer
        self.non_think_tokenizer = non_think_tokenizer

        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        # Distinguish between rl_data prompt_key and sft prompt_key
        self.rl_data_key = config.get("rl_data_key", "rl_data")
        self.rl_prompt_key = config.get("rl_prompt_key", "prompt")
        self.sft_prompt_key = config.get("sft_prompt_key", "problem")
        self.sft_response_key = config.get("sft_response_key", "solution")
        self.extra_info_key = config.get("extra_info_key", "extra_info")
        self.masked_token_index_key = config.get("masked_token_index_key", "masked_token_index")
        
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 2048)
        self.max_length = config.get("max_length", 4096)
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.return_full_prompt = config.get("return_full_prompt", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())
        self.use_shm = config.get("use_shm", False)
        self.chat_template_func = config.get("chat_template_func", None)
        self.need_tools_kwargs = config.get("need_tools_kwargs", False)
        self.filter_prompts = config.get("filter_prompts", True)
        self.serialize_dataset = False

        # Track current global_step for dynamic length reward
        self.global_step = 0
        self.total_steps = 1
        self.need_token_budget = config.get("need_token_budget", False)
        if self.need_token_budget:
            self.token_budget_instruction = config.get("token_budget_instruction", r""" IMPORTANT: In your thought process, that is, between the "<think>" and "<\think>" tags, you should use exactly {token_budget} tokens. """)
            assert "{token_budget}" in self.token_budget_instruction, "token budget instruction must contain {token_budget}"
        else:
            self.token_budget_instruction = ''
        self.init_budget = config.get("init_budget", 2048)
        self.decay_factor = config.get("decay_factor", 0.2)
        self.length_reward_max = config.get("length_reward_max", 1.0)
        self.length_reward_weight = config.get("length_reward_weight", 0.1)
        self.token_budget = self._get_token_budget()
        self._download()
        self._read_files_and_tokenize()

        # Whether to use dynamic sampling for curriculum learning
        self.use_dynamic_sampling = config.get("use_dynamic_sampling", False)
        if self.use_dynamic_sampling:
            self.init_weights = {'easy': config.get("init_weights", {}).get("easy", 0.4), 'medium': config.get("init_weights", {}).get("medium", 0.5), 'hard': config.get("init_weights", {}).get("hard", 0.1)}
            assert sum(self.init_weights.values()) == 1, "The sum of init_weights must be 1"
            self.end_weights = {'easy': config.get("end_weights", {}).get("easy", 0.15), 'medium': config.get("end_weights", {}).get("medium", 0.6), 'hard': config.get("end_weights", {}).get("hard", 0.25)}
            assert sum(self.end_weights.values()) == 1, "The sum of end_weights must be 1"
            self.stage1_progress_split = config.get("stage1_progress_split", 0.3)
            self.stage2_progress_split = config.get("stage2_progress_split", 0.7)

    def _get_token_budget(self):
        """
        Return the current token budget to use
        """
        return int(max([1, self.init_budget * self.decay_factor ** (self.global_step/self.total_steps)]))

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir, use_shm=self.use_shm)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

        # Filter out too long prompts
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            non_think_tokenizer = self.non_think_tokenizer
            processor = self.processor
            rl_data_key = self.rl_data_key
            rl_prompt_key = self.rl_prompt_key
            sft_prompt_key = self.sft_prompt_key
            sft_response_key = self.sft_response_key

            if processor is not None:
                from verl.utils.dataset.vision_utils import process_image, process_video
                raise NotImplementedError("RMT dataset does not support multi-modal data")
                # def doc2len(doc) -> int:
                #     messages = self._build_messages(doc)
                #     raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                #     images = [process_image(image) for image in messages.pop(image_key)] if image_key in messages else None
                #     videos = [process_video(video) for video in messages.pop(video_key)] if video_key in messages else None

                #     return len(processor(text=[raw_prompt], images=images, videos=videos)["input_ids"][0])

            else:

                def doc2len_think(doc, token_budget_instruction:str='') -> int:
                    rl_data = doc[rl_data_key]
                    lens = []
                    for rl_data_item in rl_data:
                        cur_chat = rl_data_item[rl_prompt_key]
                        cur_chat[0]['content'] += token_budget_instruction
                        lens.append(len(tokenizer.apply_chat_template(cur_chat, add_generation_prompt=True))+2) # +2 for buffer
                    return max(lens)

                def doc2len_non_think(doc) -> int:
                    # Use the same logic as in data processing stage
                    prompt = doc[sft_prompt_key]
                    response = doc[sft_response_key]
                    
                    # apply chat template for prompt
                    prompt_chat = [{"role": "user", "content": prompt}]
                    prompt_chat_str = non_think_tokenizer.apply_chat_template(prompt_chat, add_generation_prompt=True, tokenize=False)
                    response_chat_str = response + non_think_tokenizer.eos_token
                    
                    # tokenize separately
                    prompt_ids = non_think_tokenizer(prompt_chat_str, add_special_tokens=False)["input_ids"]
                    response_ids = non_think_tokenizer(response_chat_str, add_special_tokens=False)["input_ids"]
                    
                    # calculate total length (same as data processing stage)
                    total_length = len(prompt_ids) + len(response_ids) + 2 # +2 for buffer
                    
                    return total_length 

            self.dataframe = self.dataframe.filter(
                lambda doc: doc2len_think(doc, token_budget_instruction=self.token_budget_instruction) <= self.max_prompt_length and doc2len_non_think(doc) <= self.max_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens and doc longer than {self.max_length} tokens",
            )


            print(f"filter dataset len: {len(self.dataframe)}")

        # Process sft_data
        self.sft_prompts = self.dataframe[self.sft_prompt_key]
        # self.sft_prompts = self.sft_prompts.tolist()
        self.sft_responses = self.dataframe[self.sft_response_key]
        # self.sft_responses = self.sft_responses.tolist()

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        return len(self.dataframe)

    def _build_messages(self, example: dict):
        messages: list = example.pop(self.rl_prompt_key)

        if self.image_key in example or self.video_key in example:
            for message in messages:
                content = message["content"]
                content_list = []
                segments = re.split("(<image>|<video>)", content)
                segments = [item for item in segments if item != ""]
                for segment in segments:
                    if segment == "<image>":
                        content_list.append({"type": "image"})
                    elif segment == "<video>":
                        content_list.append({"type": "video"})
                    else:
                        content_list.append({"type": "text", "text": segment})

                message["content"] = content_list

        return messages


    def _get_dynamic_sampling_weights(self):
        """Get dynamic sampling weights - improved version

        Training strategy:
        - Early (0-30%): primarily sample easy and medium to build foundation
        - Middle (30-70%): gradually reduce easy, increase medium and hard
        - Late (70-100%): medium and hard dominate, easy is minimal

        Base ratio: 1 easy : 2 medium : 1 hard
        """
        progress = min(self.global_step / self.total_steps, 1.0)
        
        # Define 3-stage sampling strategy
        if progress < self.stage1_progress_split:  # first 30% - foundation stage
            # easy and medium dominate; keep base ratio but emphasize easy
            easy_weight = self.init_weights['easy']    # higher than base ratio (0.25)
            medium_weight = self.init_weights['medium']  # same as base ratio (0.5)
            hard_weight = self.init_weights['hard']    # lower than base ratio (0.25)
            
        elif progress < self.stage2_progress_split:  # 30%-70% - transition stage
            # gradually decrease easy; increase medium and hard
            # linearly interpolate weights
            transition_progress = (progress - self.stage1_progress_split) / (self.stage2_progress_split - self.stage1_progress_split)  # in [0,1]
            
            easy_weight = self.init_weights['easy'] + (self.end_weights['easy'] - self.end_weights['easy']) * transition_progress   # 0.4 -> 0.15
            medium_weight = self.init_weights['easy'] + (self.end_weights['medium'] - self.end_weights['medium']) * transition_progress  # 0.5 -> 0.6
            hard_weight = self.init_weights['easy'] + (self.end_weights['hard'] - self.end_weights['hard']) * transition_progress   # 0.1 -> 0.25
            
        else:  # last 30% - advanced stage
            # medium and hard dominate; close to base ratio but biased to harder
            easy_weight = self.end_weights['easy']   # keep minimal
            medium_weight = self.end_weights['medium']  # slightly higher than base ratio
            hard_weight = self.end_weights['hard']   # close to base ratio
        
        weights = {
            'easy': easy_weight, 
            'medium': medium_weight, 
            'hard': hard_weight
        }
        
        # Add logs for monitoring
        if self.global_step % 10 == 0:  # log every 10 steps
            print(f"Step {self.global_step}/{self.total_steps} ")
            print(f"(progress: {progress:.3f}) ")
            print(f"Sampling weights: {weights}")
        
        return weights

    def _apply_dynamic_sampling(self, rl_dict_list):
        """Apply dynamic sampling strategy to the RL data list

        Args:
            rl_dict_list: original RL data list

        Returns:
            list: RL data list after dynamic sampling
        """
        if not self.use_dynamic_sampling:
            return rl_dict_list
            
        # Get current sampling weights
        weights = self._get_dynamic_sampling_weights()
        
        # Choose difficulty
        import random
        levels = list(weights.keys())
        proba = list(weights.values())
    
        chosen_level = random.choices(levels, weights=proba, k=1)[0]
        candidate_data = []
        
        for rl_data in rl_dict_list:
            # Assume difficulty info is in extra_info
            difficulty_level = rl_data.get('extra_info', {}).get('level', "medium")
            if difficulty_level == chosen_level:
                candidate_data.append(rl_data)
        
        if len(candidate_data) == 1:
            return candidate_data
        else:
            return random.choices(candidate_data, k=1)
        
        
    def __getitem__(self, item):
        """
        Return both sft data and rl data.
        Note: we also return raw_input_ids so it can be combined with another chat template.
        If token budget is enabled, append token budget instruction to the prompt.
        global_step should be updated during training.
        """
        row_dict: dict = self.dataframe[item]
        rl_dict_list: list = row_dict.pop(self.rl_data_key)
        sft_dict: dict = row_dict
        masked_token_index = row_dict[self.extra_info_key][self.masked_token_index_key]
        masked_token_index = [x-1 for x in masked_token_index] # previously computed with think_tokenizer; subtract 1 for non_think_tokenizer
        model_inputs = {}

        # Process sft_data first
        tokenizer = self.non_think_tokenizer

        prompt = self.sft_prompts[item]
        response = self.sft_responses[item]

        # apply chat template
        prompt_chat = [{"role": "user", "content": prompt}]

        # string
        prompt_chat_str = tokenizer.apply_chat_template(prompt_chat, add_generation_prompt=True, tokenize=False)
        response_chat_str = response + tokenizer.eos_token

        # tokenize
        prompt_ids_output = tokenizer(prompt_chat_str, return_tensors="pt", add_special_tokens=False)
        prompt_ids = prompt_ids_output["input_ids"][0]
        prompt_attention_mask = prompt_ids_output["attention_mask"][0]

        response_ids_output = tokenizer(response_chat_str, return_tensors="pt", add_special_tokens=False)
        response_ids = response_ids_output["input_ids"][0]
        response_attention_mask = response_ids_output["attention_mask"][0]

        prompt_length = prompt_ids.shape[0]
        response_length = response_ids.shape[0]

        input_ids = torch.cat((prompt_ids, response_ids), dim=-1)
        attention_mask = torch.cat((prompt_attention_mask, response_attention_mask), dim=-1)

        # padding to max length
        sequence_length = input_ids.shape[0]
        if sequence_length < self.max_length:
            padded_input_ids = torch.ones(size=(self.max_length - sequence_length,), dtype=input_ids.dtype) * self.tokenizer.pad_token_id
            padded_attention_mask = torch.zeros(size=(self.max_length - sequence_length,), dtype=attention_mask.dtype)

            input_ids = torch.cat((input_ids, padded_input_ids))
            attention_mask = torch.cat((attention_mask, padded_attention_mask))
        elif sequence_length > self.max_length:
            if self.truncation == "left":
                # actually, left truncation may not be reasonable
                input_ids = input_ids[-self.max_length :]
                attention_mask = attention_mask[-self.max_length :]
            elif self.truncation == "right":
                input_ids = input_ids[: self.max_length]
                attention_mask = attention_mask[: self.max_length]
            elif self.truncation == "error":
                raise NotImplementedError(f"{sequence_length=} is larger than {self.max_length=}")
            else:
                raise NotImplementedError(f"Unknown truncation method {self.truncation}")

        position_ids = compute_position_id_with_mask(attention_mask)

        loss_mask = attention_mask.clone()
        if prompt_length > 1:
            # mask out prompt for SFT.
            loss_mask[: min(prompt_length, loss_mask.size(0)) - 1] = 0
        # mask out the last token in response
        loss_mask[min(prompt_length + response_length, loss_mask.size(0)) - 1] = 0
        # mask out tokens used in rl
        for index in masked_token_index:
            loss_mask[index] = 0
        
        sft_inputs =  {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
        }

        # rl data returns a list; each element follows the previous rl data format
        total_rl_inputs = []

        if self.need_token_budget:
            token_budget = self._get_token_budget()
            self.token_budget = token_budget
            token_budget_instruction = self.token_budget_instruction.format(token_budget=token_budget)
        
        # Dynamically sample RL data
        rl_dict_list = self._apply_dynamic_sampling(rl_dict_list)
        
        for rl_data in rl_dict_list:
            row_dict_for_rl = {}
            if self.need_token_budget:
                rl_data[self.rl_prompt_key][0]['content'] += token_budget_instruction
            raw_prompt = self.think_tokenizer.apply_chat_template(rl_data[self.rl_prompt_key], add_generation_prompt=True, tokenize=False)
            model_inputs = self.think_tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

            input_ids, attention_mask = verl_F.postprocess_data(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=self.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=False,
                truncation=self.truncation,
            )

            if self.processor is not None:
                raise NotImplementedError("RMT dataset does not support multi-modal data")

            position_ids = compute_position_id_with_mask(attention_mask)

            row_dict_for_rl["input_ids"] = input_ids[0]
            row_dict_for_rl["attention_mask"] = attention_mask[0]
            row_dict_for_rl["position_ids"] = position_ids[0]

            raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
            if len(raw_prompt_ids) > self.max_prompt_length:
                if self.truncation == "left":
                    raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
                elif self.truncation == "right":
                    raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
                elif self.truncation == "middle":
                    left_half = self.max_prompt_length // 2
                    right_half = self.max_prompt_length - left_half
                    raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
                elif self.truncation == "error":
                    raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

            row_dict_for_rl["raw_prompt_ids"] = raw_prompt_ids
            # encode prompts without chat template
            if self.return_raw_chat:
                row_dict_for_rl["raw_prompt"] = rl_data[self.rl_prompt_key]

            # get prompts with chat template
            if self.return_full_prompt:
                row_dict_for_rl["full_prompts"] = raw_prompt  # array of strings

            index = rl_data.get("extra_info", {}).get("index", 0)
            row_dict_for_rl["index"] = index

            data_source = rl_data.get("data_source", "unknown")
            row_dict_for_rl["data_source"] = data_source

            reward = rl_data.get("reward_model", {})
            row_dict_for_rl["reward_model"] = reward

            extra_info = rl_data.get("extra_info", {})
            row_dict_for_rl["extra_info"] = extra_info
            row_dict_for_rl["extra_info"]["tokenizer_path"] = self.non_think_tokenizer.name_or_path
            row_dict_for_rl['extra_info']['masked_token_index'] = masked_token_index
            if self.need_token_budget:
                row_dict_for_rl["extra_info"]["token_budget"] = self.token_budget
                row_dict_for_rl["extra_info"]["length_reward_max"] = self.length_reward_max
                row_dict_for_rl["extra_info"]["length_reward_weight"] = self.length_reward_weight
                row_dict_for_rl["extra_info"]["need_token_budget"] = True
            else:
                row_dict_for_rl["extra_info"]["need_token_budget"] = False
            
            total_rl_inputs.append(row_dict_for_rl)

       
        return {"sft_inputs": sft_inputs, "rl_inputs": total_rl_inputs}

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()
