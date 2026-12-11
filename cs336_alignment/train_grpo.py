import json
import random
from pathlib import Path

import torch

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.grpo import grpo_train_step
from cs336_alignment.utils import get_model_and_tokenizer
from cs336_alignment.vllm_utils import VLLMServer

root_dir = Path(__file__).parent.parent
model_dir = root_dir / "models/olmo"
# hypers
n_train_examples = 6400
n_val_examples = 1024
num_rollout_steps = 200
learning_rate = 1e-5
rollout_batch_size = train_batch_size = 64
group_size = 8
gradient_accumulation_steps = 64
sampling_temperature = 1.0
sampling_max_tokens = 512
max_grad_norm = 1.0


# load data
with open("data/gsm8k/train.jsonl", "r") as f:
    train_data = [json.loads(line) for line in f]
with open("data/gsm8k/test.jsonl", "r") as f:
    val_data = [json.loads(line) for line in f]
train_data = train_data[:n_train_examples]
val_data = val_data[:n_val_examples]

# Load prompt
with open("cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt") as f:
    prompt_template = f.read()

# start vllm
vllm = VLLMServer(
    model_id=str(model_dir),
    gpu=0,
    gpu_memory_utilization=0.25,
)
vllm.start()
vllm.init_weight_sync("cuda:0")
base_sampling_params = {
    "temperature": sampling_temperature,
    "top_p": 1.0,
    "max_tokens": sampling_max_tokens,
    "n": group_size,
    "seed": 42,
}
base_sampling_params['stop'] = ["</answer>"]
base_sampling_params['include_stop_str_in_output'] = True
completions = vllm.generate_completions(
    prompts=["start"], sampling_params=base_sampling_params
)
response = completions[0].text.strip()
if response:
    print("vllm started successfully!")

# load model
policy, tokenizer = get_model_and_tokenizer(model_dir, "cuda")
optimizer = torch.optim.AdamW(
    policy.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0, fused=True
)

for step in range(num_rollout_steps):
    inputs = random.choices(train_data, k=rollout_batch_size // group_size)
    prompts = [prompt_template.format(question=i["question"]) for i in inputs]
    answers = [i["answer"].split("####")[-1].strip() for i in inputs]
    responses = vllm.generate_completions(
        prompts=prompts, sampling_params=base_sampling_params
    )
    vllm.sleep()
    assert len(responses) == rollout_batch_size
    print("start training...")
    rollout_responses = [r.text for r in responses]
    repeated_prompt = []
    repeated_ground_truths = []
    for prompt, answer in zip(prompts, answers):
        repeated_prompt.extend([prompt] * group_size)
        repeated_ground_truths.extend([answer] * group_size)
    assert (
        len(repeated_prompt)
        == len(repeated_ground_truths)
        == len(rollout_responses)
        == rollout_batch_size
    )
    # print("response:", rollout_responses[0])
    # print("gt:", repeated_ground_truths[0])

    loss, _ = grpo_train_step(
        model=policy,
        tokenizer=tokenizer,
        optimizer=optimizer,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_grad_norm=max_grad_norm,
        reward_fn=r1_zero_reward_fn,
        repeated_prompts=repeated_prompt,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
        group_size=group_size,
    )
    print("Step:", step, f"{loss.item()=:.4f}")
    torch.cuda.empty_cache()
    vllm.wakeup()
    vllm.sync_policy_weights(policy)
