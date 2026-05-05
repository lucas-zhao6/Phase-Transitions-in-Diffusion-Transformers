"""
Forward-backward phase transition experiment on FLUX.1-dev.

Replicates the experiment from "Phase Transition in Diffusion Models" (Sclocchi et al., 2024)
but uses FLUX.1-dev (a Diffusion Transformer with flow matching) instead of DDPM U-Net,
to test whether DiTs also exhibit phase transitions.

Usage:
  # Full run (all phases)
  python flux_forward_backward.py --data_dir /path/to/imagenet/val

  # Smoke test
  python flux_forward_backward.py --data_dir /path/to/imagenet/val \
      --num_classes 1 --num_per_class 2 --sigma_values 0.0 0.5 1.0

  # Run only generation phase
  python flux_forward_backward.py --data_dir /path/to/imagenet/val --phase generate
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from torchvision.models import convnext_base, ConvNeXt_Base_Weights

# FLUX pipeline
model_path = "black-forest-labs/FLUX.1-dev"

# -----------------------------
# Utilities
# -----------------------------

def configure_runtime_for_speed():
    if not torch.cuda.is_available():
        return
    # Prioritize throughput on modern NVIDIA GPUs.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

def center_crop_and_resize(pil_image, image_size):
    w, h = pil_image.size
    crop_size = min(w, h)
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    pil_image = pil_image.crop((left, top, left + crop_size, top + crop_size))
    pil_image = pil_image.resize((image_size, image_size), Image.BICUBIC)
    return pil_image

def pil_to_tensor(pil_image):
    arr = np.array(pil_image).astype(np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor

def tensor_to_pil(tensor):
    if tensor.dim() == 4:
        tensor = tensor[0]
    arr = ((tensor.clamp(-1,1)+1)*127.5).to(torch.uint8).permute(1,2,0).cpu().numpy()
    return Image.fromarray(arr)

def calculate_shift(
    image_seq_len,
    base_seq_len=256,
    max_seq_len=4096,
    base_shift=0.5,
    max_shift=1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b

# -----------------------------
# Phase A: ConvNeXt statistics
# -----------------------------

CONVNEXT_LAYER_NAMES = [
    "features.0",
    "features.1.0","features.1.1","features.1.2",
    "features.2",
    "features.3.0","features.3.1","features.3.2",
    "features.4",
    "features.5.0","features.5.1","features.5.2","features.5.3","features.5.4",
    "features.5.5","features.5.6","features.5.7","features.5.8","features.5.9",
    "features.5.10","features.5.11","features.5.12","features.5.13","features.5.14",
    "features.5.15","features.5.16","features.5.17","features.5.18","features.5.19",
    "features.5.20","features.5.21","features.5.22","features.5.23","features.5.24",
    "features.5.25","features.5.26",
    "features.6",
    "features.7.0","features.7.1","features.7.2",
    "classifier"
]

def load_convnext(device="cuda"):
    weights = ConvNeXt_Base_Weights.DEFAULT
    model = convnext_base(weights=weights)
    model.eval().to(device)
    preprocess = weights.transforms()
    def prep(img_tensor):
        img_uint8 = ((img_tensor+1)*127.5).clamp(0,255).to(torch.uint8)
        return preprocess(img_uint8)
    return model, prep, CONVNEXT_LAYER_NAMES

def compute_classifier_stats(args):
    stats_path = os.path.join(args.output_dir, "classifier_stats.pkl")

    print("[Phase A] Computing ConvNeXt stats...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, layer_names = load_convnext(device)

    activations_size, activations_mean, activations_var = {}, {}, {}
    def get_hook(name):
        def hook(module,input,output):
            act = output.detach()
            if act.ndim==4: act_size=act.shape[0]*act.shape[2]*act.shape[3]; act_mean=act.sum((0,2,3),keepdim=True); act_var=(act**2).sum((0,2,3),keepdim=True)
            elif act.ndim==2: act_size=act.shape[0]*act.shape[1]; act_mean=act.sum((0,1),keepdim=True); act_var=(act**2).sum((0,1),keepdim=True)
            else: return
            if name in activations_mean:
                activations_size[name]+=act_size
                activations_mean[name]+=act_mean
                activations_var[name]+=act_var
            else:
                activations_size[name]=act_size
                activations_mean[name]=act_mean
                activations_var[name]=act_var
        return hook

    hooks=[]
    named_modules=dict(model.named_modules())
    for layer in layer_names:
        hooks.append(named_modules[layer].register_forward_hook(get_hook(layer)))

    # Use ALL images in the data directory for robust statistics
    # (the paper computes stats on the full ImageNet-1k validation set)
    all_images=[]
    for cls in sorted(os.listdir(args.data_dir)):
        cls_dir=os.path.join(args.data_dir,cls)
        if not os.path.isdir(cls_dir): continue
        for f in sorted(os.listdir(cls_dir)):
            if f.lower().endswith((".jpg",".jpeg",".png")):
                all_images.append(os.path.join(cls_dir,f))

    for img_path in tqdm(all_images, desc="Computing stats"):
        pil_img = Image.open(img_path).convert("RGB")
        pil_img = center_crop_and_resize(pil_img, 256)
        img_tensor = pil_to_tensor(pil_img).to(device)
        with torch.inference_mode():
            model(preprocess(img_tensor))

    for k in activations_size:
        activations_mean[k] = activations_mean[k].clone() / activations_size[k]
        activations_var[k] = activations_var[k].clone() / activations_size[k]
        activations_mean[k] = activations_mean[k].cpu().numpy()
        activations_var[k] = activations_var[k].cpu().numpy()

    for h in hooks: h.remove()
    with open(stats_path,"wb") as f: pickle.dump({"activations_mean":activations_mean,"activations_var":activations_var,"num_images":len(all_images)},f)
    print(f"[Phase A] Saved stats to {stats_path}")
    del model

# -----------------------------
# Phase B: FLUX generation
# -----------------------------
def load_flux_pipeline(model_path):
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    return pipe

def encode_image_to_latent(pipe,img_tensor):
    vae=pipe.vae
    dtype=next(vae.parameters()).dtype
    device=next(vae.parameters()).device
    img_tensor=img_tensor.to(device,dtype=dtype)
    with torch.inference_mode():
        enc_out=vae.encode(img_tensor)
        latent=enc_out.latent_dist.sample() if hasattr(enc_out,"latent_dist") else enc_out[0]
        if hasattr(vae.config,"shift_factor") and vae.config.shift_factor is not None:
            latent=(latent-vae.config.shift_factor)*vae.config.scaling_factor
        else:
            latent=latent*vae.config.scaling_factor
    return latent

def decode_latent_to_image(pipe,latent):
    vae=pipe.vae
    dtype=next(vae.parameters()).dtype
    device=next(vae.parameters()).device
    latent=latent.to(device,dtype=dtype)
    with torch.inference_mode():
        if hasattr(vae.config,"shift_factor") and vae.config.shift_factor is not None:
            latent=latent/vae.config.scaling_factor+vae.config.shift_factor
        else: latent=latent/vae.config.scaling_factor
        dec_out=vae.decode(latent,return_dict=False)
        image=dec_out[0] if isinstance(dec_out,tuple) else dec_out.sample
    return image

def add_noise_flow_matching(latent_x0,sigma,generator=None):
    noise=torch.randn(latent_x0.shape,generator=generator,device=latent_x0.device,dtype=latent_x0.dtype)
    return (latent_x0 if sigma==0.0 else (1.0-sigma)*latent_x0+sigma*noise), noise

def denoise_latent_with_flux(
    pipe,
    noisy_latent,
    sigma,
    num_inference_steps,
    guidance_scale,
    prompt_embeds,
    pooled_prompt_embeds,
    text_ids,
):
    sigma = float(max(0.0, min(1.0, sigma)))
    if sigma == 0.0:
        return noisy_latent

    transformer = pipe.transformer
    device = next(transformer.parameters()).device
    dtype = next(transformer.parameters()).dtype

    latents = noisy_latent.to(device=device, dtype=dtype)
    batch_size, num_channels_latents, latent_h, latent_w = latents.shape
    latents = pipe._pack_latents(latents, batch_size, num_channels_latents, latent_h, latent_w)
    latent_image_ids = pipe._prepare_latent_image_ids(batch_size, latent_h // 2, latent_w // 2, device, latents.dtype)

    # Start denoising from a sigma-dependent point in the default FLUX schedule.
    sigma_schedule = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps, dtype=np.float32)
    start_idx = int(round((1.0 - sigma) * (len(sigma_schedule) - 1)))
    start_idx = max(0, min(start_idx, len(sigma_schedule) - 1))
    denoise_sigmas = sigma_schedule[start_idx:].tolist()

    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    pipe.scheduler.set_timesteps(sigmas=denoise_sigmas, device=device, mu=mu)
    timesteps = pipe.scheduler.timesteps
    pipe.scheduler.set_begin_index(0)

    guidance = None
    if pipe.transformer.config.guidance_embeds:
        guidance = torch.full([latents.shape[0]], guidance_scale, device=device, dtype=torch.float32)

    with torch.inference_mode():
        for t in timesteps:
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            noise_pred = pipe.transformer(
                hidden_states=latents,
                timestep=timestep / 1000,
                guidance=guidance,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_image_ids,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    image_h = latent_h * pipe.vae_scale_factor
    image_w = latent_w * pipe.vae_scale_factor
    latents = pipe._unpack_latents(latents, image_h, image_w, pipe.vae_scale_factor)
    return latents

def run_forward_backward_generation(args):
    recon_dir=os.path.join(args.output_dir,"reconstructed")
    os.makedirs(recon_dir,exist_ok=True)
    class_dirs=[d for d in sorted(os.listdir(args.data_dir)) if os.path.isdir(os.path.join(args.data_dir,d))][:args.num_classes]
    image_list=[]
    for idx,cls in enumerate(class_dirs):
        cls_dir=os.path.join(args.data_dir,cls)
        for f in sorted(os.listdir(cls_dir))[:args.num_per_class]:
            if f.lower().endswith((".jpg",".jpeg",".png")):
                image_list.append((os.path.join(cls_dir,f),idx))
    if len(image_list) == 0:
        print("[Phase B] No images found for generation. Check --data_dir / class folders / --num_classes / --num_per_class.")
        return
    with open(os.path.join(args.output_dir,"image_list.json"),"w") as f:
        json.dump([(p,c) for p,c in image_list],f)
    pipe=load_flux_pipeline(args.model_path)
    device="cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        pipe.to(device)
    pipe.transformer = torch.compile(pipe.transformer, mode="reduce-overhead")
    prompt_text = args.prompt
    with torch.inference_mode():
        prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
            prompt=prompt_text,
            prompt_2=prompt_text,
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )
    processed=0; t_start=time.time()
    for img_idx,(img_path,cls_idx) in enumerate(image_list):
        pil_img=Image.open(img_path).convert("RGB")
        pil_img=center_crop_and_resize(pil_img,args.image_size)
        img_tensor=pil_to_tensor(pil_img)
        latent_x0=encode_image_to_latent(pipe,img_tensor)
        for sigma in args.sigma_values:
            sigma_dir=os.path.join(recon_dir,f"sigma_{sigma:.2f}"); os.makedirs(sigma_dir,exist_ok=True)
            out_path=os.path.join(sigma_dir,f"{os.path.splitext(os.path.basename(img_path))[0]}_s{sigma:.2f}.png")
            if args.skip_existing and os.path.exists(out_path): continue
            noisy_latent,_=add_noise_flow_matching(latent_x0,sigma,generator=torch.Generator(device=latent_x0.device).manual_seed(42+img_idx))
            denoised_latent = denoise_latent_with_flux(
                pipe=pipe,
                noisy_latent=noisy_latent,
                sigma=sigma,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                text_ids=text_ids,
            )
            recon_tensor=decode_latent_to_image(pipe,denoised_latent)
            tensor_to_pil(recon_tensor.float()).save(out_path)
            processed+=1
            if processed%10==0:
                elapsed=time.time()-t_start; rate=processed/elapsed; eta=(len(image_list)*len(args.sigma_values)-processed)/rate
                print(f"[{processed}] {rate:.1f} img/s, ETA {eta/60:.0f}min")
    del pipe

# -----------------------------
# Phase C: Classifier evaluation
# -----------------------------
def run_classifier_evaluation(args):
    stats_path=os.path.join(args.output_dir,"classifier_stats.pkl")
    if not os.path.exists(stats_path):
        print("[Phase C] ERROR: Run stats first"); return
    with open(stats_path,"rb") as f: stats=pickle.load(f)
    # activations_mean={k:torch.tensor(v).to("cuda") for k,v in stats["activations_mean"].items()}
    # activations_var={k:torch.tensor(v).to("cuda") for k,v in stats["activations_var"].items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    activations_mean = {k: torch.tensor(v).to(device) for k, v in stats["activations_mean"].items()}
    activations_var = {k: torch.tensor(v).to(device) for k, v in stats["activations_var"].items()}
    with open(os.path.join(args.output_dir,"image_list.json"),"r") as f: image_list=json.load(f)
    model,preprocess,layer_names=load_convnext(device)
    activations={}
    hooks=[]
    # for ln in layer_names: hooks.append(dict(model.named_modules())[ln].register_forward_hook(lambda m,i,o: activations.update({ln:o.detach()})))

    def get_hook(name):
        def hook(module, input, output):
            activations[name] = output.detach()
        return hook
    
    hooks = []
    named_modules = dict(model.named_modules())
    
    for ln in layer_names:
        hooks.append(named_modules[ln].register_forward_hook(get_hook(ln)))
    
    cosine_sim_fn=torch.nn.CosineSimilarity(dim=1,eps=1e-8)
    recon_dir=os.path.join(args.output_dir,"reconstructed"); act_diff_dir=os.path.join(args.output_dir,"activation_diffs"); logits_dir=os.path.join(args.output_dir,"logits"); os.makedirs(act_diff_dir,exist_ok=True); os.makedirs(logits_dir,exist_ok=True)
    for sigma in args.sigma_values:
        act_diff_path=os.path.join(act_diff_dir,f"act_diff_sigma_{sigma:.2f}.pkl")
        logits_path=os.path.join(logits_dir,f"logits_sigma_{sigma:.2f}.pkl")
        all_diffs,all_logits_start,all_logits_sample=[],[],[]
        for img_path,cls_idx in tqdm(image_list,desc=f"sigma={sigma:.2f}",leave=False):
            img_basename=os.path.splitext(os.path.basename(img_path))[0]; recon_path=os.path.join(recon_dir,f"sigma_{sigma:.2f}",f"{img_basename}_s{sigma:.2f}.png")
            if not os.path.exists(recon_path): continue
            pil_orig=Image.open(img_path).convert("RGB"); pil_orig=center_crop_and_resize(pil_orig,256); tensor_orig=pil_to_tensor(pil_orig).to(device)
            pil_recon=Image.open(recon_path).convert("RGB"); tensor_recon=pil_to_tensor(pil_recon).to(device)
            with torch.inference_mode():
                activations.clear()
                logits_orig = model(preprocess(tensor_orig))
                act_orig={k:activations[k].clone() for k in layer_names}
                activations.clear()
                logits_recon = model(preprocess(tensor_recon))
                act_recon={k:activations[k].clone() for k in layer_names}
            # whitening
            def whiten_act(act_dict): return {k:(act_dict[k]-activations_mean[k])/torch.sqrt(activations_var[k]+1e-8) for k in act_dict}
            act_orig_whiten,act_recon_whiten=whiten_act(act_orig),whiten_act(act_recon)
            layer_sims=[cosine_sim_fn(act_orig_whiten[layer].flatten(1),act_recon_whiten[layer].flatten(1)).mean().item() for layer in layer_names]
            all_diffs.append(layer_sims)
            all_logits_start.append(logits_orig.detach().cpu().numpy())
            all_logits_sample.append(logits_recon.detach().cpu().numpy())
        with open(act_diff_path,"wb") as f: pickle.dump(all_diffs,f)
        with open(logits_path,"wb") as f: pickle.dump({"start":all_logits_start,"sample":all_logits_sample},f)
    for h in hooks:
        h.remove()
    
    del model
    print("[Phase C] Evaluation complete.")

# -----------------------------
# Phase D: Plot
# -----------------------------

def _get_module_indices():
    """Map each hooked layer name to its index in the full named_modules() list."""
    model = convnext_base(weights=None)
    all_names = [name for name, _ in model.named_modules() if name]
    indices = {}
    for layer_name in CONVNEXT_LAYER_NAMES:
        indices[layer_name] = all_names.index(layer_name) + 1
    return indices

def _kde_mode(values):
    """Estimate the mode of a 1-D sample via Gaussian KDE."""
    from scipy.stats import gaussian_kde
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return np.nan
    try:
        kde = gaussian_kde(values)
        grid = np.linspace(values.min(), values.max(), 500)
        return grid[np.argmax(kde(grid))]
    except Exception:
        return np.nanmedian(values)

def _load_max_cosine(act_diff_dir, sigmas, n_layers):
    """Load per-layer cosine similarities and return the MODE of the
    empirical distribution (peak of KDE) for each layer × sigma,
    following Sclocchi et al.'s 'maximum of empirical distribution'."""
    max_cosine = np.full((n_layers, len(sigmas)), np.nan)
    for si, sigma in enumerate(sigmas):
        act_diff_path = os.path.join(act_diff_dir, f"act_diff_sigma_{sigma:.2f}.pkl")
        if not os.path.exists(act_diff_path):
            print(f"[Phase D] Missing {act_diff_path}, skipping sigma={sigma}")
            continue
        with open(act_diff_path, "rb") as f:
            all_diffs = pickle.load(f)
        if len(all_diffs) == 0:
            continue
        sims_array = np.array(all_diffs)
        for li in range(n_layers):
            max_cosine[li, si] = _kde_mode(sims_array[:, li])
    return max_cosine

def _add_colorbar(fig, ax, cmap, norm, module_indices, use_cax=False):
    import matplotlib.pyplot as _plt
    sm = _plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    if use_cax:
        cbar = fig.colorbar(sm, cax=ax)
    else:
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    all_idx = sorted(module_indices.values())
    n_ticks = 4
    stride = max(1, len(all_idx) // n_ticks)
    tick_positions = all_idx[::stride]
    if all_idx[-1] not in tick_positions:
        tick_positions.append(all_idx[-1])
    tick_labels = ["logits" if v == module_indices["classifier"] else str(v)
                   for v in tick_positions]
    cbar.set_ticks(tick_positions)
    cbar.set_ticklabels(tick_labels)
    cbar.set_label("layer", fontsize=11, labelpad=10)

def run_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    act_diff_dir = os.path.join(args.output_dir, "activation_diffs")
    layer_names = CONVNEXT_LAYER_NAMES
    n_layers = len(layer_names)
    module_indices = _get_module_indices()
    max_module_idx = max(module_indices.values())

    cmap = plt.cm.Spectral
    norm = Normalize(vmin=0, vmax=max_module_idx)

    # --- Plot 1: full range (all sigmas) + derivative panel ---
    sigmas_full = sorted(args.sigma_values)
    max_cosine_full = _load_max_cosine(act_diff_dir, sigmas_full, n_layers)

    fig1, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 8), height_ratios=[3, 2], sharex=True)

    for li in range(n_layers):
        is_logits = (layer_names[li] == "classifier")
        midx = module_indices[layer_names[li]]
        c = cmap(norm(midx))
        ax_top.plot(
            sigmas_full, max_cosine_full[li],
            marker="o" if is_logits else None,
            markersize=4 if is_logits else 0,
            linewidth=2.5 if is_logits else 1.2,
            color=c,
            alpha=1.0 if is_logits else 0.7,
        )
        if len(sigmas_full) > 1:
            dsigma = np.diff(sigmas_full)
            dcosine = -np.diff(max_cosine_full[li])
            deriv = dcosine / dsigma
            sigma_mid = [(sigmas_full[j] + sigmas_full[j + 1]) / 2 for j in range(len(dsigma))]
            ax_bot.plot(
                sigma_mid, deriv,
                marker="o" if is_logits else None,
                markersize=4 if is_logits else 0,
                linewidth=2.5 if is_logits else 1.2,
                color=c,
                alpha=1.0 if is_logits else 0.7,
            )

    ax_top.set_ylabel(r"cosine similarity $(A_t, A_0)$ — mode", fontsize=13)
    ax_top.set_title(
        "FLUX.1-dev forward-backward: ConvNeXt activations\n"
        "(mode of empirical distribution; cf. Sclocchi et al., 2024, Fig. 2)",
        fontsize=12,
    )
    ax_top.set_ylim(-0.05, 1.05)
    ax_top.grid(True, alpha=0.3)

    ax_bot.set_xlabel(r"$\sigma$ (noise level)", fontsize=13)
    ax_bot.set_ylabel(r"$-\,d\,(\mathrm{sim})\,/\,d\sigma$", fontsize=13)
    ax_bot.set_title("Rate of similarity drop (peaks = sharpest transitions)", fontsize=11)
    ax_bot.grid(True, alpha=0.3)

    fig1.subplots_adjust(right=0.82)
    cbar_ax = fig1.add_axes([0.88, 0.15, 0.02, 0.7])
    _add_colorbar(fig1, cbar_ax, cmap, norm, module_indices, use_cax=True)
    out1 = os.path.join(args.output_dir, "phase_transition_full.png")
    fig1.savefig(out1, dpi=200)
    plt.close(fig1)
    print(f"[Phase D] Saved full-range plot to {out1}")

    # --- Plot 2: image grid (rows = best phase-transition images, cols = sigma values) ---
    with open(os.path.join(args.output_dir, "image_list.json"), "r") as f:
        image_list = json.load(f)

    n_rows = 3
    logits_dir = os.path.join(args.output_dir, "logits")
    n_images = len(image_list)

    class_matches = {}
    for sigma in sigmas_full:
        logits_path = os.path.join(logits_dir, f"logits_sigma_{sigma:.2f}.pkl")
        if not os.path.exists(logits_path):
            continue
        with open(logits_path, "rb") as f:
            logits_data = pickle.load(f)
        starts = np.array(logits_data["start"]).squeeze()
        samples = np.array(logits_data["sample"]).squeeze()
        pred_start = np.argmax(starts, axis=1)
        pred_sample = np.argmax(samples, axis=1)
        class_matches[sigma] = (pred_start == pred_sample)

    scores = np.full(n_images, np.inf)
    confidences = np.zeros(n_images)

    sigma0_path = os.path.join(logits_dir, "logits_sigma_0.00.pkl")
    if os.path.exists(sigma0_path):
        with open(sigma0_path, "rb") as f:
            s0 = pickle.load(f)
        starts_0 = np.array(s0["start"]).squeeze()
        exp_l = np.exp(starts_0 - starts_0.max(axis=1, keepdims=True))
        confidences = exp_l.max(axis=1) / exp_l.sum(axis=1)

    for i in range(n_images):
        last_match = -1.0
        first_differ = 2.0
        for sigma in sorted(class_matches.keys()):
            if class_matches[sigma][i]:
                last_match = sigma
            else:
                first_differ = min(first_differ, sigma)
        scores[i] = last_match - first_differ

    ranking = np.lexsort((-confidences, scores))
    chosen = ranking[:n_rows].tolist()
    print(f"[Phase D] Selected image indices for grid: {chosen}")

    recon_dir = os.path.join(args.output_dir, "reconstructed")
    grid_sigmas = [0.0, 0.4, 0.5, 0.6, 1.0]

    fig3, axes = plt.subplots(n_rows, len(grid_sigmas), figsize=(2.2 * len(grid_sigmas), 2.5 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for row, img_idx in enumerate(chosen):
        img_path, _ = image_list[img_idx]
        img_basename = os.path.splitext(os.path.basename(img_path))[0]
        for col, sigma in enumerate(grid_sigmas):
            ax = axes[row][col]
            if sigma == 0.0:
                pil_img = Image.open(img_path).convert("RGB")
                pil_img = center_crop_and_resize(pil_img, 256)
            else:
                recon_path = os.path.join(recon_dir, f"sigma_{sigma:.2f}", f"{img_basename}_s{sigma:.2f}.png")
                if os.path.exists(recon_path):
                    pil_img = Image.open(recon_path).convert("RGB")
                else:
                    pil_img = Image.new("RGB", (256, 256), (128, 128, 128))
            ax.imshow(pil_img)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(rf"$\sigma={sigma:.1f}$", fontsize=11)
            if col == 0 and sigma == 0.0:
                ax.set_ylabel(f"image {img_idx}", fontsize=9)

    fig3.suptitle("Forward-backward reconstructions at varying noise levels", fontsize=14, y=1.01)
    fig3.tight_layout()
    out3 = os.path.join(args.output_dir, "forward_backward_grid.png")
    fig3.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close(fig3)
    print(f"[Phase D] Saved image grid to {out3}")

# -----------------------------
# Main
# -----------------------------
if __name__=="__main__":
    configure_runtime_for_speed()
    parser=argparse.ArgumentParser()
    parser.add_argument("--data_dir",type=str,required=True)
    parser.add_argument("--output_dir",type=str,default="./results")
    parser.add_argument("--phase",type=str,choices=["stats","generate","evaluate","plot","all"],default="all")
    parser.add_argument("--num_classes",type=int,default=1)
    parser.add_argument("--num_per_class",type=int,default=2)
    parser.add_argument("--sigma_values",type=float,nargs="+",default=[0.0,0.5,1.0])
    parser.add_argument("--image_size",type=int,default=256)
    parser.add_argument("--skip_existing",action="store_true")
    parser.add_argument("--num_inference_steps",type=int,default=50)
    parser.add_argument("--guidance_scale",type=float,default=1.0)
    parser.add_argument("--prompt",type=str,default="")
    parser.add_argument("--stats_num_images",type=int,default=500)
    parser.add_argument("--model_path",type=str,default=model_path)
    args=parser.parse_args()

    os.makedirs(args.output_dir,exist_ok=True)
    if args.phase in ["stats","all"]: compute_classifier_stats(args)
    if args.phase in ["generate","all"]: run_forward_backward_generation(args)
    if args.phase in ["evaluate","all"]: run_classifier_evaluation(args)
    if args.phase in ["plot","all"]: run_plot(args)