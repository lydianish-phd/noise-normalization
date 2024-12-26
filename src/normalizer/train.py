import os, argparse
import torch
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    MBartForConditionalGeneration,
    MBart50TokenizerFast
)
from multilexnorm import (
    init_multilexnorm_tokenizer,
    preprocess_train_data
)
from datasets import (
    load_dataset,
    interleave_datasets,
)
from transformers import (
    TrainingArguments,
    EarlyStoppingCallback,
)
from accelerate import Accelerator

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
    args = parser.parse_args()

    accelerator = Accelerator()


    print("Initializing tokenizer and model...")
    model_checkpoint = "facebook/mbart-large-50"
    tokenizer = init_multilexnorm_tokenizer(model_checkpoint, "en_XX")
    model = MBartForConditionalGeneration.from_pretrained(model_checkpoint)


    print("Loading datasets...")
    data_path =  os.path.join(os.environ["DATASETS"], "rosonar/monolingual/oscar2301_eng_decontam_part2-0.txt")
    data = load_dataset("text", data_files=data_path, streaming=True)
    #data = data["train"].train_test_split(test_size=0.01)
    
    print("Preprocessing data...")
    
    torch.manual_seed(args.seed)
    tok_data = data.map(preprocess_train_data, batched=True, fn_kwargs={"tokenizer": tokenizer}, remove_columns=["text"])

    print("Instantiating data collator...")

    data_collator = accelerator.prepare(DataCollatorForSeq2Seq(tokenizer, model=model))

    print("Training student model...")

    checkpoint_dir = f"{args.output_dir}/models"
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=checkpoint_dir,
        fp16=True,
        log_level="info",
        logging_dir=f"{args.output_dir}/tensorboard",
        logging_strategy="steps",
        #eval_strategy="steps",
        save_strategy="steps",
        #load_best_model_at_end=True,
        #metric_for_best_model="loss",
        report_to="tensorboard",
        push_to_hub=False,
        dataloader_num_workers=args.dataloader_workers,
        auto_find_batch_size=True,
        # per_device_train_batch_size=8,
        gradient_accumulation_steps=args.accumulation_steps,
        #eval_accumulation_steps=args.accumulation_steps,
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
        #eval_steps=20_000,
        seed=args.seed,
        resume_from_checkpoint=checkpoint_dir
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tok_data["train"],
        #eval_dataset=tok_data["test"],
        data_collator=data_collator,
        tokenizer=tokenizer,
        # callbacks=[EarlyStoppingCallback(early_stopping_patience=10)],
    )

    resume_from_checkpoint = args.resume_last and os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) > 0
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

