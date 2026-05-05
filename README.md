# FLUX Forward–Backward Experiment Setup

## Download data (mini-imagenet)

```bash
python download_mini_imagenet.py --split test --output_dir ./mini_imagenet
```

## Set up environment
```bash
# Create virtual environment
python -m venv ~/myenv
source ~/myenv/bin/activate

# Install requirements
pip install -r requirements.txt
```

## Download Flux weights
Download to scratch not to actual disk (you will exceed the disk quota)

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='black-forest-labs/FLUX.1-dev', local_dir='/vast/palmer/home.mccleary/il355/palmer_scratch/FLUX.1-dev')"
```

## Sanity check
```bash
python flux_forward_backward.py \
  --data_dir ./mini_imagenet \
  --output_dir /vast/palmer/home.mccleary/il355/palmer_scratch/flux_sanity_check \
  --num_classes 1 \
  --num_per_class 1 \
  --sigma_values 0.0 0.5 \
  --phase all \
  --skip_existing
```

Results are stored in `/vast/palmer/home.mccleary/il355/palmer_scratch/flux_sanity_check/`