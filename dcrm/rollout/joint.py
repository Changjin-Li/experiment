"""Joint video + action denoising with an optional video initialisation.

MoT mode ``action_attends_video``: action tokens attend the full video, video
never attends action.  The video branch may start from a state produced by a
memory initialisation (``init_video`` / ``init_sigma``); the action branch always
starts from pure noise, so the action is sampled with the remembered scene in
view and PDMS can be measured on the same rollout.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from dcrm.rollout.video import sigma_schedule


@torch.no_grad()
def _mot_forward(
    model,
    video_pre,
    action_pre,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mot = model.mot
    names = list(mot.expert_order)
    tokens = {"video": video_pre["tokens"], "action": action_pre["tokens"]}
    freqs = {"video": video_pre["freqs"], "action": action_pre["freqs"]}
    t_mod = {"video": video_pre["t_mod"], "action": action_pre["t_mod"]}
    payload = {
        "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
        "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
    }
    sv = int(tokens["video"].shape[1])
    sa = int(tokens["action"].shape[1])

    for layer_idx in range(mot.num_layers):
        q_chunks, k_chunks, v_chunks = [], [], []
        cached = {}
        for name in names:
            expert = mot.mixtures[name]
            block = expert.blocks[layer_idx]
            q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = (
                mot._build_expert_attention_io(
                    expert, block, tokens[name], freqs[name], t_mod[name]
                )
            )
            q_chunks.append(q)
            k_chunks.append(k)
            v_chunks.append(v)
            cached[name] = (
                block, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc
            )

        mixed = mot._mixed_attention(
            q_cat=torch.cat(q_chunks, dim=1),
            k_cat=torch.cat(k_chunks, dim=1),
            v_cat=torch.cat(v_chunks, dim=1),
            attention_mask=mask,
        )
        start = 0
        for name, seq_len in ((names[0], sv), (names[1], sa)):
            end = start + seq_len
            block, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = cached[name]
            tokens[name] = mot._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gc,
                mixed_slice=mixed[:, start:end, :],
                context_payload=payload[name],
            )
            start = end

    return tokens["video"], tokens["action"]


@torch.no_grad()
def denoise_joint(
    model,
    first_frame_latents: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    num_inference_steps: int = 10,
    seed: int = 0,
    action_horizon: int = 8,
    rand_device: str = "cpu",
    return_latents: bool = False,
    init_video: Optional[torch.Tensor] = None,
    init_sigma: float = 1.0,
):
    """Jointly denoise video and one action sample.

    ``init_video`` is a full latent clip ``[1, C, T, h, w]`` used as the starting
    state of the video branch; ``init_sigma`` is its noise level (1.0 = pure
    noise).  Requires ``model.mot_attention_mask_mode == "action_attends_video"``.

    Returns ``{"action": [T,3], "latents_video": [...], "latents_action": [...]}``.
    """
    ve = model.video_expert
    ae = model.action_expert
    vae = model.vae
    device = first_frame_latents.device
    dtype = first_frame_latents.dtype

    latent_t = (num_frames - 1) // vae.temporal_downsample_factor + 1
    latent_h = height // vae.upsampling_factor
    latent_w = width // vae.upsampling_factor

    gen_v = torch.Generator(device=rand_device).manual_seed(seed)
    gen_a = torch.Generator(device=rand_device).manual_seed(seed)
    if init_video is None:
        latents_video = torch.randn(
            (1, vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=gen_v, device=rand_device, dtype=torch.float32,
        ).to(device=device, dtype=dtype)
    else:
        latents_video = init_video.to(device=device, dtype=dtype).clone()
    latents_video[:, :, 0:1] = first_frame_latents.clone()
    latents_action = torch.randn(
        (1, action_horizon, ae.action_dim),
        generator=gen_a, device=rand_device, dtype=torch.float32,
    ).to(device=device, dtype=dtype)

    _, timesteps_v, deltas_v = sigma_schedule(
        model, init_sigma, num_inference_steps, device, dtype
    )
    _, timesteps_a, deltas_a = sigma_schedule(model, 1.0, num_inference_steps, device, dtype)
    for timestep_v, delta_v, timestep_a, delta_a in zip(
        timesteps_v, deltas_v, timesteps_a, deltas_a
    ):
        video_pre = ve.pre_dit(
            x=latents_video,
            timestep=timestep_v.unsqueeze(0),
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
        )
        action_pre = ae.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_a.unsqueeze(0),
            context=context,
            context_mask=context_mask,
        )
        mask = model._build_mot_attention_mask(
            video_seq_len=int(video_pre["tokens"].shape[1]),
            action_seq_len=int(action_pre["tokens"].shape[1]),
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=device,
        )
        tokens_v, tokens_a = _mot_forward(model, video_pre, action_pre, mask)
        pred_video = ve.post_dit(tokens_v, video_pre)
        pred_action = ae.post_dit(tokens_a, action_pre)
        latents_video = model.infer_video_scheduler.step(pred_video, delta_v, latents_video)
        if model.action_prediction_type == "sample":
            pred_action = model._action_x_to_v(pred_action, latents_action, timestep_a)
        latents_action = model.infer_action_scheduler.step(pred_action, delta_a, latents_action)
        latents_video[:, :, 0:1] = first_frame_latents.clone()

    out = {"action": latents_action[0].detach().float().cpu()}
    if return_latents:
        out["latents_video"] = latents_video
        out["latents_action"] = latents_action
    return out
