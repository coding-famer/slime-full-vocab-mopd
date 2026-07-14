"""Standalone OPD full-vocabulary KL distillation loss (user-provided custom_loss).

This is a *user-provided* loss, not a framework feature. It computes the full-vocabulary
KL divergence between the student (training) policy and one or more frozen teacher models,
using the reusable primitives in ``slime_plugins.opd_full_vocab``. By default the loss is
pure distillation (``loss = coef * KL``) with no policy-gradient term.

Wire it up with:

    --loss-type custom_loss
    --custom-loss-function-path examples.mopd.opd_loss.opd_loss_function
    --use-opd --opd-type megatron
    --opd-full-vocab-kl
    --opd-full-vocab-kl-alpha 1.0      # 0=forward KL(teacher||student), 1=reverse, 0.5=JSD
    --opd-full-vocab-kl-coef 1.0
    --opd-full-vocab-kl-tile-size 128

Single-teacher: provide ``--opd-teacher-load <ckpt>``.
Multi-teacher: provide teacher entries via ``--megatron-config-path`` (role: teacher) and
tag each sample with ``teacher_id`` in its dataset metadata.

The teacher hidden states (``batch["teacher_response_hidden_states"]``) and per-sample
``batch["teacher_ids"]`` are produced by the teacher forward pass in the actor; the teacher
lm_head weights live in ``TeacherHeadRegistry``. This loss only consumes them.
"""

from slime_plugins.opd_full_vocab.kl import compute_full_vocab_kl_per_token, compute_multi_teacher_kl_per_token
from slime_plugins.opd_full_vocab.registry import TeacherHeadRegistry


def opd_loss_function(args, batch, logits, sum_of_sample_mean):
    """Pure full-vocab KL distillation loss.

    Signature matches ``policy_loss_function`` so the framework's ``loss_function``
    dispatcher and ``--recompute-loss-function`` checkpoint wrapper invoke it identically.

    Returns:
        (loss, metrics): scalar loss tensor and a dict of detached metric scalars.
    """
    total_lengths = batch["total_lengths"]
    response_lengths = batch["response_lengths"]
    coef = args.opd_full_vocab_kl_coef if args.opd_full_vocab_kl_coef is not None else args.opd_kl_coef
    teacher_configs = args.opd_teachers

    teacher_ids = batch.get("teacher_ids")
    if len(teacher_configs) == 1:
        teacher_cfg = teacher_configs[0]
        teacher_weight = TeacherHeadRegistry.require(teacher_cfg["tag"])
        kl_per_token = compute_full_vocab_kl_per_token(
            student_logits=logits,
            teacher_hs=batch["teacher_response_hidden_states"],
            teacher_weight=teacher_weight,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            tile_size=args.opd_full_vocab_kl_tile_size,
            alpha=args.opd_full_vocab_kl_alpha,
        )
    elif len(teacher_configs) > 1:
        if teacher_ids is None:
            raise ValueError("Multi-teacher OPD requires teacher_ids in the training batch")
        teacher_weights = {}
        for teacher_cfg in teacher_configs:
            teacher_weights[teacher_cfg["id"]] = TeacherHeadRegistry.require(teacher_cfg["tag"])

        kl_per_token = compute_multi_teacher_kl_per_token(
            student_logits=logits,
            teacher_hs=batch["teacher_response_hidden_states"],
            teacher_ids=teacher_ids,
            teacher_weights=teacher_weights,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            tile_size=args.opd_full_vocab_kl_tile_size,
            alpha=args.opd_full_vocab_kl_alpha,
        )
    else:
        raise RuntimeError("OPD custom loss requires at least one configured teacher")

    kl = sum_of_sample_mean(kl_per_token)
    loss = coef * kl
    return loss, {
        "loss": loss.clone().detach(),
        "opd_full_vocab_kl_loss": kl.clone().detach(),
    }
