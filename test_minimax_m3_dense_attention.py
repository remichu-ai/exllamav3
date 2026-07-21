import argparse
import time

import torch

from exllamav3 import Cache, Config, Generator, Model, Tokenizer


DEFAULT_MODEL_DIR = "/mnt/nvme2n1/gallama2/models/MiniMax-M3-exl3-3bpw-rtx6000-5090-4090"
DEFAULT_USE_PER_DEVICE = "88,28,21,21,21,21"



def parse_key_int_map(value):
    result = {}
    if not value:
        return result
    for item in value.split(","):
        key, raw_int = item.split("=", 1)
        result[key.strip()] = int(raw_int)
    return result

def parse_args():
    parser = argparse.ArgumentParser(description="MiniMax-M3 EXL3 dense-attention smoke test")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--cache-size", type=int, default=3072)
    parser.add_argument("--use-per-device", default=DEFAULT_USE_PER_DEVICE)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--tensor-p", action="store_true")
    parser.add_argument("--tp-dev-limits", default="attn=4,moe=6,mlp=4,linear=4")
    parser.add_argument("--tp-backend", default="native")
    parser.add_argument("--tp-output-device", type=int, default=None)
    parser.add_argument("--moe-tensor-split", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip-long", action="store_true")
    return parser.parse_args()


def print_cuda_memory():
    for idx in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(idx)
        used_gib = (total - free) / 1024**3
        total_gib = total / 1024**3
        print(f"cuda:{idx} used={used_gib:.2f}GiB total={total_gib:.2f}GiB", flush=True)


def render_prompt(tokenizer, system_prompt, user_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.hf_render_chat_template(
        messages,
        add_generation_prompt=True,
        thinking_mode="disabled",
    )


def run_case(generator, tokenizer, name, user_prompt, max_new_tokens):
    prompt = render_prompt(tokenizer, "You are a concise assistant.", user_prompt)
    input_ids = tokenizer.encode(prompt, encode_special_tokens=True)
    print(f"CASE {name} prompt_tokens {input_ids.shape[-1]}", flush=True)

    start = time.time()
    response = generator.generate(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        stop_conditions=[tokenizer.eos_token_id],
        completion_only=True,
        encode_special_tokens=True,
    )
    print(f"CASE {name} generated in {time.time() - start:.2f}s", flush=True)
    print(f"CASE {name} RESPONSE_START")
    print(response)
    print(f"CASE {name} RESPONSE_END")


def main():
    args = parse_args()
    use_per_device = [float(part) for part in args.use_per_device.split(",")]

    print("model_dir", args.model_dir, flush=True)
    print(
        "cuda devices",
        torch.cuda.device_count(),
        [torch.cuda.get_device_name(idx) for idx in range(torch.cuda.device_count())],
        flush=True,
    )

    config = Config.from_directory(args.model_dir)
    print(
        "config",
        type(config).__name__,
        config.arch_string,
        getattr(config, "tensor_prefix", None),
        config.hidden_size,
        config.num_hidden_layers,
        flush=True,
    )

    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=args.cache_size, max_batch_size=args.max_batch_size)

    tp_dev_limits = parse_key_int_map(args.tp_dev_limits) if args.tensor_p else None
    tp_options = {"moe_tensor_split": args.moe_tensor_split} if args.tensor_p else None

    print(
        "loading",
        "tensor_p" if args.tensor_p else "layer_split",
        "use_per_device",
        use_per_device,
        "tp_dev_limits",
        tp_dev_limits,
        "tp_options",
        tp_options,
        flush=True,
    )
    start = time.time()
    model.load(
        use_per_device=use_per_device,
        tensor_p=args.tensor_p,
        tp_dev_limits=tp_dev_limits,
        tp_backend=args.tp_backend,
        tp_output_device=args.tp_output_device,
        tp_options=tp_options,
        progressbar=True,
        max_batch_size=args.max_batch_size,
        verbose=args.verbose,
    )
    print(f"loaded in {time.time() - start:.1f}s", flush=True)
    print_cuda_memory()

    tokenizer = Tokenizer.from_config(config)
    print(
        "eos",
        config.eos_token_id,
        config.eos_token_id_list,
        tokenizer.eos_token_id,
        tokenizer.eos_token,
        flush=True,
    )
    generator = Generator(model=model, cache=cache, tokenizer=tokenizer)

    run_case(generator, tokenizer, "math", "Solve: if x + 7 = 19, what is x?", 32)

    if not args.skip_long:
        filler = "\n".join(
            f"Line {idx}: this is filler text about GPUs and servers."
            for idx in range(1, 150)
        )
        long_user = (
            "Remember this code near the beginning: RAVEN-42.\n"
            + filler
            + "\nQuestion: What code did I ask you to remember? Answer only the code."
        )
        run_case(generator, tokenizer, "long_needle", long_user, 16)


if __name__ == "__main__":
    main()
