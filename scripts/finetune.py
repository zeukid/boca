from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any


DEFAULT_BASE_MODEL = "microsoft/Phi-3.5-mini-instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a causal language model with QLoRA on an exported agent dataset."
    )
    parser.add_argument("dataset", type=Path, help="Path to a JSON or JSONL dataset.")
    parser.add_argument("--agent", required=True, help="Agent name used to filter and name the adapter.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")


def format_example(example: dict[str, Any], tokenizer: Any) -> dict[str, str]:
    if isinstance(example.get("text"), str):
        return {"text": example["text"]}

    messages = example.get("messages")
    if isinstance(messages, list):
        return {
            "text": tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    system = example.get("system")
    user = example.get("user", example.get("prompt", example.get("instruction")))
    assistant = example.get(
        "assistant",
        example.get("completion", example.get("output", example.get("response"))),
    )
    if isinstance(user, str) and isinstance(assistant, str):
        input_text = example.get("input")
        if isinstance(input_text, str) and input_text:
            user = f"{user}\n\n{input_text}"
        turns = []
        if isinstance(system, str) and system:
            turns.append({"role": "system", "content": system})
        turns.extend(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        )
        return {
            "text": tokenizer.apply_chat_template(
                turns,
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    raise ValueError(
        "Each row must contain `text`, `messages`, or a supported prompt/response pair."
    )


def main() -> None:
    args = parse_args()

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Install requirements.txt before running this script."
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training with bitsandbytes requires a CUDA-capable GPU.")

    dataset_path = args.dataset.resolve()
    if not dataset_path.is_file():
        raise SystemExit(f"Dataset not found: {dataset_path}")
    if dataset_path.suffix.lower() not in {".json", ".jsonl"}:
        raise SystemExit("Dataset must be a .json or .jsonl file.")

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    if "agent" in dataset.column_names:
        dataset = dataset.filter(lambda row: row["agent"] == args.agent)
    if len(dataset) == 0:
        raise SystemExit(f"No training examples found for agent {args.agent!r}.")

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = dataset.map(
        lambda row: format_example(row, tokenizer),
        remove_columns=dataset.column_names,
        desc="Formatting training examples",
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )

    output_dir = args.output_dir or (
        Path("models") / f"{safe_name(args.agent)}_{safe_name(args.base_model)}_lora"
    )
    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="epoch",
        gradient_checkpointing=True,
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16,
        optim="paged_adamw_8bit",
        report_to="none",
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    print(f"Adapter saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
