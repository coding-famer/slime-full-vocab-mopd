"""Integration test: OPD full-vocab KL with same-model-as-teacher (self-distillation).

Validates:
1. Sampled-token reconstruction equivalence (assert_reconstructed_token_log_probs_close)
2. Same-model-teacher KL ≈ 0 (ci_assert_zero_kl on first rollout)
3. Training completes without error

Uses Qwen2.5-0.5B with the same checkpoint as both actor and teacher.
"""

import os

import slime.utils.external_utils.command_utils as U

TIGHT_DEVICE_MEMORY = U.get_bool_env_var("SLIME_TEST_TIGHT_DEVICE_MEMORY", "1")

MODEL_NAME = "Qwen2.5-0.5B-Instruct"
MODEL_TYPE = "qwen2.5-0.5B"
NUM_GPUS = 4


def prepare():
    U.exec_command("mkdir -p /root/models /root/datasets")
    U.exec_command(f"hf download Qwen/{MODEL_NAME} --local-dir /root/models/{MODEL_NAME}")
    U.hf_download_dataset("zhuzilin/dapo-math-17k")


def execute():
    model_path = f"/root/models/{MODEL_NAME}"

    ckpt_args = f"--hf-checkpoint {model_path}/ " f"--ref-load {model_path}/ "

    rollout_args = (
        "--prompt-data /root/datasets/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type deepscaler "
        "--num-rollout 2 "
        "--rollout-batch-size 8 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 2048 "
        "--rollout-temperature 1.0 "
        "--global-batch-size 32 "
        "--balance-data "
    )

    perf_args = (
        "--tensor-model-parallel-size 1 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 4096 "
    )

    # OPD with same model as teacher (self-distillation for KL≈0 validation).
    # Full-vocab KL is a user-provided custom loss (examples/mopd/opd_loss.py).
    opd_args = (
        "--use-opd "
        "--opd-type megatron "
        f"--opd-teacher-load {model_path}_slime/ "
        "--opd-kl-coef 0.1 "
        "--opd-full-vocab-kl "
        "--opd-full-vocab-kl-alpha 0.0 "
        "--opd-full-vocab-kl-coef 0.1 "
        "--opd-full-vocab-kl-tile-size 64 "
        "--loss-type custom_loss "
        "--custom-loss-function-path examples.mopd.opd_loss.opd_loss_function "
    )

    grpo_args = (
        "--advantage-estimator grpo " "--use-kl-loss " "--kl-loss-coef 0.00 " "--entropy-coef 0.00 " "--eps-clip 0.2 "
    )

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    sglang_args = (
        "--rollout-num-gpus-per-engine 1 "
        f"--sglang-mem-fraction-static {0.5 if TIGHT_DEVICE_MEMORY else 0.6} "
        "--sglang-cuda-graph-max-bs 16 "
    )

    ci_args = "--ci-test "

    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 4 "
        "--colocate "
        "--megatron-to-hf-mode bridge "
    )

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{optimizer_args} "
        f"{grpo_args} "
        f"{opd_args} "
        f"{U.get_default_wandb_args(__file__)} "
        f"{perf_args} "
        f"{sglang_args} "
        f"{ci_args} "
        f"{misc_args} "
    )

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=NUM_GPUS,
        megatron_model_type=MODEL_TYPE,
    )


if __name__ == "__main__":
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute()
