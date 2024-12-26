import os, argparse
import torch
import evaluate
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    MBartForConditionalGeneration,
    EarlyStoppingCallback,
)
from multilexnorm import (
    init_multilexnorm_tokenizer,
    preprocess_input,
    postprocess_output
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

    print("Initializing tokenizer, model and metric...")
    
    model_checkpoint = "facebook/mbart-large-50"
    tokenizer = init_multilexnorm_tokenizer(model_checkpoint, "en_XX")
    model = MBartForConditionalGeneration.from_pretrained(model_checkpoint)
    chrf_metric = evaluate.load("chrf")

    print("Defining data preprocessing and postprocessing functions...")
    
    def preprocess_train_data(examples):
        src_texts = []
        tgt_texts = []
        for text in examples['text']:
            src_text, tgt_text = preprocess_input(text, args.mask_prob, tokenizer.mask_token, tokenizer.sep_token)
            src_texts.append(src_text)
            tgt_texts.append(tgt_text)
        model_inputs = tokenizer(src_texts, return_tensors="pt", padding="max_length", truncation=True)
        labels = tokenizer(tgt_texts, return_tensors="pt", padding="max_length", truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def postprocess_text(preds, labels):
        preds = [ ' '.join(postprocess_output(text, tokenizer.src_lang, tokenizer.sep_token, tokenizer.eos_token)) for text in preds ]
        labels = [ [' '.join(postprocess_output(text, tokenizer.src_lang, tokenizer.sep_token, tokenizer.eos_token))] for text in labels ]
        return preds, labels
    
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=False)
        # Replace -100 in the labels as we can't decode them.
        labels[labels == -100] = tokenizer.pad_token_id
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=False)
        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)
        result = chrf_metric.compute(predictions=decoded_preds, references=decoded_labels, word_order=2) # word_order=2 for chrf++
        return {"chrf++": result["score"]}

    print("Loading datasets...")
    
    data_path =  os.path.join(os.environ["DATASETS"], "rosonar/monolingual")
    data = load_dataset("text", data_files={"train": f"{data_path}/train.txt", "valid": f"{data_path}/train.txt"}, streaming=True)
    data["train"] = data["train"].shuffle(seed=args.seed+DATA_SEED_OFFSET, buffer_size=10_000)
    
    print("Preprocessing data...")
    
    torch.manual_seed(args.seed+DATA_SEED_OFFSET*2)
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
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="chrf++",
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
        model=model,
        args=training_args,
        train_dataset=tok_data["train"],
        eval_dataset=tok_data["valid"],
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=10)],
        compute_metrics=compute_metrics,
    )

    resume_from_checkpoint = args.resume_last and os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) > 0
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

