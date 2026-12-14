PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=2,3 \
uv run torchrun \
  --standalone \
  --nproc_per_node=2 \
  src/train_joint.py \
  --config /home/igarashi_25/DFM/configs/cityscapes/original/ecld/joint_256x512_800ep_resume499_align_weight_0.1.yaml


PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=2,3 \
uv run torchrun \
  --standalone \
  --nproc_per_node=2 \
  src/train_joint.py \
  --config /home/igarashi_25/DFM/configs/cityscapes/original/ecld/joint_256x512_800ep_align_weight_0.1_ecld_weight_0.2_resume_latest.yaml
