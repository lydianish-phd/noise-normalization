import os, argparse
import torch
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
)
from multilexnorm import (
    MultiLexNormalizer
)
from datasets import (
    load_dataset,
    interleave_datasets,
)
from accelerate import Accelerator

DATA_SEED_OFFSET = 100

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output-dir", help="path to output directory", type=str)
    parser.add_argument("--resume-last", help="whether to resume training from last checkpoint", type=bool, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--lr-scheduler-type", type=str, default="linear")
    parser.add_argument("--ugc-en", help="use artificial UGC English in training data", type=bool, default=True)
    parser.add_argument("--dataloader-workers", help="number of workers for data loading", type=int, default=8)
    parser.add_argument("--single-mse-loss", help="use single MSE loss for distillation", default=False, action="store_true")
    parser.add_argument("--pooling-mode", help="pooling mode for student model", type=str, default="mean")
    parser.add_argument("--mask-prob", help="probability of masking token spans in input", type=float, default=0.35)
    args = parser.parse_args()

    accelerator = Accelerator()

    print("Initializing MultiLexNorm model...")
    
    model_checkpoint = "facebook/mbart-large-50"
    normalizer = MultiLexNormalizer(
        model_checkpoint, 
        lang="en_XX", 
        process_id=accelerator.process_index, 
        num_process=accelerator.num_processes
    )
    
    print("Loading datasets...")
    
    data_path =  os.path.join(os.environ["DATASETS"], "rosonar/monolingual")
    data = load_dataset("text", data_files={"train": f"{data_path}/train.txt", "valid": f"{data_path}/valid.txt"}, streaming=True)
    data["train"] = data["train"].shuffle(seed=args.seed+DATA_SEED_OFFSET, buffer_size=10_000)
    
    print("Preprocessing data...")
    
    torch.manual_seed(args.seed+DATA_SEED_OFFSET*2)
    tok_data = data.map(normalizer.preprocess_train_data, batched=True, remove_columns=["text"])

    print("Instantiating data collator...")

    data_collator = accelerator.prepare(DataCollatorForSeq2Seq(normalizer.tokenizer, model=normalizer.model))

    print("Training student model...")

    checkpoint_dir = f"{args.output_dir}/models"
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=checkpoint_dir,
        fp16=True,
        log_level="info",
        logging_dir=f"{args.output_dir}/tensorboard",
        logging_strategy="steps",
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="chrf++",
        predict_with_generate=True,
        report_to="tensorboard",
        push_to_hub=False,
        dataloader_num_workers=args.dataloader_workers,
        auto_find_batch_size=True,
        # per_device_train_batch_size=8,
        gradient_accumulation_steps=args.accumulation_steps,
        eval_accumulation_steps=args.accumulation_steps,
        remove_unused_columns=False,
        #num_train_epochs=10,
        max_steps=10_267_792,
        warmup_steps=10_000,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_epsilon=1e-6,
        weight_decay=0.01,
        save_steps=20_000,
        logging_steps=100,
        eval_steps=500, #20_000,
        seed=args.seed,
        resume_from_checkpoint=checkpoint_dir
    )

    trainer = Seq2SeqTrainer(
        model=normalizer.model,
        args=training_args,
        train_dataset=tok_data["train"],
        eval_dataset=tok_data["valid"],
        data_collator=data_collator,
        tokenizer=normalizer.tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=10)],
        compute_metrics=normalizer.compute_metrics,
    )

    resume_from_checkpoint = args.resume_last and os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) > 0
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

