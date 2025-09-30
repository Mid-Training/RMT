# Reinforcement Mid-Training
This repo provides the source code & data for paper "Reinforcement Mid-Training".

Paper: https://arxiv.org/pdf/2509.24375

## 1. Install environment

```bash
mkdir environment
uv venv environment/RMT --python 3.10
source environment/RMT/bin/activate
uv pip install -r requirements.txt --no-build-isolation
uv pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## 2. Start ray

```bash
# on head node
source environment/RMT/bin/activate
ray start --head --dashboard-host=0.0.0.0; ray status

# on each worker node
source environment/RMT/bin/activate
ray start --address='your_head_node_ip:6379'; ray status
```


## 3. Run training scripts

All scripts are standard bash files. Activate your virtual environment first and run. 

```bash
# for reinforcement mid-training
bash runs/rmt.sh

# for continual post-training
bash runs/cpt.sh
```

Each script exposes hyperparameters near the top (batch sizes, sequence lengths, rollout counts, etc.). Adjust them as needed to fit your hardware.


## 4. Reference

```
@article{rmt,
  title={Reinforcement Mid-Training},
  author={Tian, Yijun and Chen, Shaoyu and Xu, Zhichao and Wang, Yawei and Bi, Jinhe and Han, Peng and Wang, Wei},
  journal={arXiv preprint arXiv:2509.24375},
  year={2025}
}
```