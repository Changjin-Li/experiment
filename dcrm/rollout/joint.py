"""Joint video+action denoising with video-side KV memory.

MoT mode `action_attends_video`: action tokens attend to the full video, video never
attends to action.  Memory K/V is appended to the video key set; video queries attend
to it, action queries do not, so memory reaches the action only through the generated
video tokens.  This is the causal path for evaluating rollout-side memory with PDM.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from .kv import VideoKV, prefill_video_kv


@torch.no_grad()
def _mot_forward_with_memory(
    model,
    video_pre,
    action_pre,
    mask: torch.Tensor,
    memory: Sequence[VideoKV],
    action_sees_memory: bool = False,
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

        q_cat = torch.cat(q_chunks, dim=1)
        k_cat = torch.cat(k_chunks, dim=1)
        v_cat = torch.cat(v_chunks, dim=1)
        if memory:
            mem_k = [m.layers[layer_idx]["k"].to(q_cat.device) * m.gate for m in memory]
            mem_v = [m.layers[layer_idx]["v"].to(q_cat.device) * m.gate for m in memory]
            mk = torch.cat(mem_k, dim=1)
            mv = torch.cat(mem_v, dim=1)
            nmem = int(mk.shape[1])
            k_cat = torch.cat([k_cat, mk], dim=1)
            v_cat = torch.cat([v_cat, mv], dim=1)
            rows = sv + sa
            cols = rows + nmem
            mask_ext = torch.zeros((rows, cols), dtype=torch.bool, device=q_cat.device)
            mask_ext[:, :rows] = mask
            # video queries see memory; action queries reach it only via video tokens
            mask_ext[:sv, rows:] = True
            if action_sees_memory:
                mask_ext[sv:, rows:] = True
        else:
            mask_ext = mask

        mixed = mot._mixed_attention(
            q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=mask_ext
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
def denoise_joint_with_memory(
    model,
    first_frame_latents: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    memory: Optional[Sequence[VideoKV]] = None,
    num_inference_steps: int = 20,
    seed: int = 0,
    action_horizon: int = 8,
    rand_device: str = "cpu",
    sigma_shift: Optional[float] = None,
    return_latents: bool = False,
    action_sees_memory: bool = False,
    adapter=None,
    init_latents_video: Optional[torch.Tensor] = None,
    start_sigma: Optional[float] = None,
    context_latents: Optional[torch.Tensor] = None,
):
    """Jointly denoise video and one action sample, with optional video memory.

    Requires ``model.mot_attention_mask_mode == "action_attends_video"``.

    Two ways of using the remembered clip, both leaving the planner's own
    sampling untouched (the action keeps the full noise schedule and its step
    count):

    * ``context_latents``: the clip is prefilled once and appended as fixed
      attention columns, so the generated video -- and the action that attends
      it -- is built with the remembered scene in view;
    * ``init_latents_video`` + ``start_sigma``: the clip *replaces the Gaussian
      noise* the video ODE starts from. The prototype latent is noised to
      ``start_sigma`` (flow matching: ``(1-s)*z0 + s*eps``) and integrated back
      to zero on the scheduler's own grid, i.e. the scene is reconstructed from
      memory instead of from scratch. ``start_sigma`` without
      ``init_latents_video`` is the control: same starting noise level, no
      memory.

    Returns ``{"action": [T,3], "latents_video": [...], "latents_action": [...]}``.
    """
    ve = model.video_expert
    ae = model.action_expert
    vae = model.vae
    device = first_frame_latents.device
    dtype = first_frame_latents.dtype
    active = [m for m in (memory or []) if m is not None and m.gate > 0.0]
    if context_latents is not None:
        active = active + [prefill_video_kv(model, context_latents, context, context_mask)]

    latent_t = (num_frames - 1) // vae.temporal_downsample_factor + 1
    latent_h = height // vae.upsampling_factor
    latent_w = width // vae.upsampling_factor

    gen_v = torch.Generator(device=rand_device).manual_seed(seed)
    gen_a = torch.Generator(device=rand_device).manual_seed(seed)
    if start_sigma is not None and not 0.0 < float(start_sigma) <= 1.0:
        raise ValueError("start_sigma must be in (0, 1]")
    if init_latents_video is not None and start_sigma is None:
        raise ValueError("init_latents_video requires start_sigma")
    video_level = 1.0 if start_sigma is None else float(start_sigma)
    noise_video = torch.randn(
        (1, vae.model.z_dim, latent_t, latent_h, latent_w),
        generator=gen_v, device=rand_device, dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    if init_latents_video is not None:
        prototype = init_latents_video.to(device=device, dtype=dtype)
        if tuple(prototype.shape[-3:]) != (latent_t, latent_h, latent_w):
            raise ValueError(
                f"init latent shape {tuple(prototype.shape)} does not match "
                f"{(1, vae.model.z_dim, latent_t, latent_h, latent_w)}"
            )
        latents_video = (1.0 - video_level) * prototype + video_level * noise_video
    else:
        latents_video = noise_video * video_level
    latents_action = torch.randn(
        (1, action_horizon, ae.action_dim),
        generator=gen_a, device=rand_device, dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    latents_video[:, :, 0:1] = first_frame_latents.clone()

    if start_sigma is None:
        ts_v, ds_v = model.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
    else:
        # Same step count as the action, just starting at the prior's noise
        # level: a uniform sigma grid down to zero, so the memory path and the
        # plain path differ only in where the video ODE starts.
        sigmas = torch.linspace(
            float(start_sigma), 0.0, num_inference_steps + 1,
            device=device, dtype=torch.float32,
        )
        ts_v = (sigmas[:-1] * float(model.infer_video_scheduler.num_train_timesteps)).to(
            dtype=latents_video.dtype
        )
        ds_v = (sigmas[1:] - sigmas[:-1]).to(dtype=latents_video.dtype)
    ts_a, ds_a = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=num_inference_steps,
        device=device,
        dtype=latents_action.dtype,
        shift_override=sigma_shift,
    )
    for tv, dv, ta, da in zip(ts_v, ds_v, ts_a, ds_a):
        timestep_v = tv.unsqueeze(0).to(dtype=dtype, device=device)
        timestep_a = ta.unsqueeze(0).to(dtype=dtype, device=device)
        video_pre = ve.pre_dit(
            x=latents_video,
            timestep=timestep_v,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
        )
        action_pre = ae.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_a,
            context=context,
            context_mask=context_mask,
        )
        mask = model._build_mot_attention_mask(
            video_seq_len=int(video_pre["tokens"].shape[1]),
            action_seq_len=int(action_pre["tokens"].shape[1]),
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=device,
        )
        tokens_v, tokens_a = _mot_forward_with_memory(
            model, video_pre, action_pre, mask, active,
            action_sees_memory=action_sees_memory,
        )
        if adapter is not None:
            tokens_a = adapter(
                tokens_a.float(), video_pre["tokens"].float()
            ).to(tokens_a.dtype)
        pred_video = ve.post_dit(tokens_v, video_pre)
        pred_action = ae.post_dit(tokens_a, action_pre)
        latents_video = model.infer_video_scheduler.step(pred_video, dv, latents_video)
        if model.action_prediction_type == "sample":
            pred_action = model._action_x_to_v(pred_action, latents_action, timestep_a)
        latents_action = model.infer_action_scheduler.step(pred_action, da, latents_action)
        latents_video[:, :, 0:1] = first_frame_latents.clone()

    out = {"action": latents_action[0].detach().float().cpu()}
    if return_latents:
        out["latents_video"] = latents_video
        out["latents_action"] = latents_action
    return out


@torch.no_grad()
def infer_action_with_prior(
    model,
    input_image: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    priors: Sequence[Optional[torch.Tensor]],
    start_sigmas: Sequence[float],
    steps: int,
    proprio: Optional[torch.Tensor] = None,
    action_horizon: int = 8,
    seed: int = 0,
    rand_device: str = "cpu",
) -> torch.Tensor:
    """Action-only sampling initialized from memory priors.

    ``priors[i]`` is a clean [T, action_dim] normalized action sequence (or
    ``None`` for a pure-noise row); row ``i`` starts the flow ODE at
    ``start_sigmas[i]`` and is integrated to zero with ``steps`` Euler steps.
    Rows can therefore mix memory-initialized and random candidates in one
    batch with different start levels.
    """
    ve = model.video_expert
    ae = model.action_expert
    mot = model.mot
    device = input_image.device
    dtype = input_image.dtype
    batch = len(priors)
    if len(start_sigmas) != batch:
        raise ValueError("priors and start_sigmas must have the same length")

    rows = []
    for i, (prior, s0) in enumerate(zip(priors, start_sigmas)):
        gen = torch.Generator(device=rand_device).manual_seed(int(seed) + i)
        eps = torch.randn((action_horizon, ae.action_dim), generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        if prior is None:
            rows.append(eps * float(s0))
        else:
            p = torch.as_tensor(prior, device=device, dtype=dtype)
            rows.append((1.0 - float(s0)) * p + float(s0) * eps)
    latents = torch.stack(rows, dim=0)

    first = model._encode_input_image_latents_tensor(input_image)
    if first.shape[0] == 1 and batch > 1:
        first = first.repeat(batch, *([1] * (first.ndim - 1)))
    fuse = bool(getattr(ve, "fuse_vae_embedding_in_latents", False))

    if context.ndim == 2:
        context = context.unsqueeze(0)
    if context_mask.ndim == 1:
        context_mask = context_mask.unsqueeze(0)
    if proprio is not None:
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        proprio = proprio.to(device=device, dtype=dtype)
        context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)
    if batch > 1:
        context = context.expand(batch, -1, -1)
        context_mask = context_mask.expand(batch, -1)

    timestep_video = torch.zeros((batch,), dtype=first.dtype, device=device)
    video_pre = ve.pre_dit(
        x=first,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=action_horizon,
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=device,
    )
    video_kv_cache = mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={"context": video_pre["context"], "mask": video_pre["context_mask"]},
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )

    s0 = torch.tensor(start_sigmas, dtype=torch.float32, device=device)
    for k in range(steps):
        sigma = s0 * (1.0 - float(k) / float(steps))
        sigma_next = s0 * (1.0 - float(k + 1) / float(steps))
        delta = (sigma_next - sigma).to(dtype=dtype)
        timestep = (sigma * 1000.0).to(dtype=dtype)
        pred = model._predict_action_noise_with_cache(
            latents_action=latents,
            timestep_action=timestep,
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        if model.action_prediction_type == "sample":
            pred = model._action_x_to_v(pred, latents, timestep)
        latents = latents + pred * delta.view(-1, 1, 1)
    return latents


def sample_action_from_mix(
    model,
    image_latents: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    prior: torch.Tensor,
    noise: torch.Tensor,
    alpha: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Action-only flow ODE started from a learned memory/noise mix.

    ``alpha`` is the injection strength per sample: ``alpha = 0`` starts the ODE
    from pure noise (plain sampling) and ``alpha = 1`` from the raw memory
    trajectory. Unlike :func:`infer_action_with_prior` this path is not wrapped
    in ``no_grad``, so a gate that produces ``alpha`` can be trained end to end
    through the sampler. First-frame latents and the video KV cache do not
    depend on ``alpha`` and are computed once without gradients.

    Shapes: ``image_latents`` [B, C, 1, h, w], ``context`` [B, L, D],
    ``prior``/``noise`` [B, T, A], ``alpha`` [B, 1] or [B].
    """
    ve = model.video_expert
    batch = prior.shape[0]
    dtype = prior.dtype
    device = prior.device

    weight = alpha.reshape(batch, 1, 1).to(dtype=dtype)
    latents = weight * prior + (1.0 - weight) * noise

    fuse = bool(getattr(ve, "fuse_vae_embedding_in_latents", False))
    with torch.no_grad():
        video_pre = ve.pre_dit(
            x=image_latents,
            timestep=torch.zeros((batch,), dtype=image_latents.dtype, device=device),
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = model._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=int(prior.shape[1]),
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=device,
        )
        video_kv_cache = model.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )

    sigma0 = 1.0 - alpha.reshape(batch)
    for k in range(steps):
        sigma = sigma0 * (1.0 - float(k) / float(steps))
        sigma_next = sigma0 * (1.0 - float(k + 1) / float(steps))
        delta = (sigma_next - sigma).to(dtype=dtype)
        timestep = (sigma * 1000.0).to(dtype=dtype)
        pred = model._predict_action_noise_with_cache(
            latents_action=latents,
            timestep_action=timestep,
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        if model.action_prediction_type == "sample":
            pred = model._action_x_to_v(pred, latents, timestep)
        latents = latents + pred * delta.view(-1, 1, 1)
    return latents


def sample_action_with_memory_kv(
    model,
    image_latents: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    memory_kv: Sequence[dict],
    memory_bias: torch.Tensor,
    prior: torch.Tensor,
    noise: torch.Tensor,
    alpha: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Action-only flow ODE conditioned on video-side memory K/V.

    The memory clip of an earlier visit is prefilled once through the frozen
    video DiT (see ``dcrm.rollout.kv.prefill_video_kv``) and the resulting K/V
    are appended as extra video columns. Action queries attend them with an
    additive per-sample bias: a very negative bias removes the memory (soft
    switch off) and a positive bias raises its attention weight, so both
    ``alpha`` (flow initialization) and ``bias`` (visual memory strength) are
    differentiable and trainable end to end.

    Shapes: ``image_latents`` [B, C, 1, h, w], ``memory_kv[i]['k']`` [B, Sm, D],
    ``prior``/``noise`` [B, T, A], ``alpha`` [B], ``memory_bias`` [B].
    """
    ae = model.action_expert
    mot = model.mot
    batch = prior.shape[0]
    dtype = prior.dtype
    device = prior.device

    weight = alpha.reshape(batch, 1, 1).to(dtype=dtype)
    latents = weight * prior + (1.0 - weight) * noise
    memory_seq_len = int(memory_kv[0]["k"].shape[1])

    fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    with torch.no_grad():
        video_pre = model.video_expert.pre_dit(
            x=image_latents,
            timestep=torch.zeros((batch,), dtype=image_latents.dtype, device=device),
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        video_mask = model._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=int(prior.shape[1]),
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=device,
        )
        frame_kv = mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=video_mask[:video_seq_len, :video_seq_len],
        )
        first_frame_tokens = min(int(video_pre["meta"]["tokens_per_frame"]), video_seq_len)

    action_len = int(prior.shape[1])
    total = video_seq_len + memory_seq_len + action_len
    # SDPA expects [B, head, L, S]; a 3D mask would be read as the head dimension.
    mask = torch.full((batch, 1, action_len, total), float("-inf"), device=device)
    mask[:, :, :, :first_frame_tokens] = 0.0
    mask[:, :, :, video_seq_len + memory_seq_len :] = 0.0
    bias = memory_bias.reshape(batch, 1, 1, 1).to(device=device, dtype=mask.dtype)
    mask[:, :, :, video_seq_len : video_seq_len + memory_seq_len] = bias
    mask = mask.to(dtype=dtype)

    sigma0 = 1.0 - alpha.reshape(batch)
    for k in range(steps):
        sigma = sigma0 * (1.0 - float(k) / float(steps))
        sigma_next = sigma0 * (1.0 - float(k + 1) / float(steps))
        delta = (sigma_next - sigma).to(dtype=dtype)
        timestep = (sigma * 1000.0).to(dtype=dtype)
        action_pre = ae.pre_dit(
            action_tokens=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        tokens = action_pre["tokens"]
        for layer_idx in range(mot.num_layers):
            block = ae.blocks[layer_idx]
            q, k_a, v_a, residual, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = (
                mot._build_expert_attention_io(
                    ae, block, tokens, action_pre["freqs"], action_pre["t_mod"]
                )
            )
            k_cat = torch.cat([frame_kv[layer_idx]["k"], memory_kv[layer_idx]["k"], k_a], dim=1)
            v_cat = torch.cat([frame_kv[layer_idx]["v"], memory_kv[layer_idx]["v"], v_a], dim=1)
            mixed = mot._mixed_attention(q_cat=q, k_cat=k_cat, v_cat=v_cat, attention_mask=mask)
            tokens = mot._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gc,
                mixed_slice=mixed,
                context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            )
        pred = ae.post_dit(tokens, action_pre)
        if model.action_prediction_type == "sample":
            pred = model._action_x_to_v(pred, latents, timestep)
        latents = latents + pred * delta.view(-1, 1, 1)
    return latents
